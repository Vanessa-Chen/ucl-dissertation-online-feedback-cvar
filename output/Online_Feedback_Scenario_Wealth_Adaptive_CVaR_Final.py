"""Final online-feedback CVaR controller with scenario-wealth drawdown.

The final implementation contains two integrated adaptive mechanisms:

1. gamma, lambda and kappa are updated causally at month-end from trailing
   realised return, Expected Shortfall/drawdown and turnover measurements;
2. the two-period problem carries scenario wealth and running peaks.  The one
   bilinear two-period compounding term is handled by sequential convex
   approximation (SCA), then checked using exact compounded scenario wealth.
"""
from pathlib import Path
import gc
import hashlib
import importlib.metadata
import platform
import numpy as np
import pandas as pd
import cvxpy as cp

ROOT = Path(__file__).resolve().parents[1]
ASSETS=['Global_Equity','Bond','Listed_Private_Equity','Infrastructure','Real_Estate','Gold','Commodity','Natural_Resources']
MODEL_INPUTS=ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar'/'inputs'
DAILY=pd.read_csv(MODEL_INPUTS/'daily_asset_returns_2008_to_2025.csv',index_col=0,parse_dates=True)[ASSETS].sort_index()
MONTHLY=pd.read_csv(MODEL_INPUTS/'monthly_returns_2008-01_to_2025-12.csv',index_col=0,parse_dates=True)[ASSETS].sort_index()
CASH_YIELD=pd.read_csv(ROOT/'data'/'DGS3MO_2008_2025.csv',index_col=0,parse_dates=True).iloc[:,0]
CASH_YIELD=pd.to_numeric(CASH_YIELD,errors='coerce').sort_index().ffill()
CASH_DAILY_RETURN=(1+CASH_YIELD/100)**(1/252)-1

BASE = dict(alpha=.95,lookback=60,horizon=2,max_weight=.40,transaction_cost_bps=10,
        stop_loss=.08,take_profit=.30,take_profit_fraction=.50,no_trade_band=.02,
        recovery_speed=.25,drawdown_limit=.10,drawdown_penalty=.005,
        gamma=.25,lam=1.0,kappa=.02,mean_shrinkage=.60,
        portfolio_dd_control=True,portfolio_warning=.05,
        portfolio_action=.08,portfolio_limit=.10,
        portfolio_action_exposure=.25,portfolio_limit_exposure=.10,
        portfolio_soft_recovery=True,portfolio_recovery_threshold=.30,
        portfolio_recovery_scale=1.5,portfolio_recovery_max=.60,
        feedback_window=126,feedback_step=.005,
        return_gain=1.0,es_gain=1.0,drawdown_gain=1.0,
        turnover_gain=1.0,target_turnover=3.00,
        gamma_min=.25,gamma_max=1.50,
        lambda_min=.50,lambda_max=6.00,
        kappa_min=.005,kappa_max=.20,
        drawdown_epsilon=.01,sca_iterations=3,sca_tolerance=1e-5,
        scenario_weighting='equal',scenario_half_life_months=24.,
        calibration_start='2008-01-01',calibration_end='2017-12-31')


def historical_es(x,alpha=.95):
    x=pd.Series(x).dropna();q=x.quantile(1-alpha)
    return float(-x[x<=q].mean())


def metrics(r,turnover=None):
    r=pd.Series(r).dropna();wealth=(1+r).cumprod();ann=wealth.iloc[-1]**(252/len(r))-1;vol=r.std()*np.sqrt(252)
    # Conventional Sharpe Ratio with a zero risk-free rate.  Unlike annualised
    # geometric return, the Sharpe numerator is the annualised arithmetic mean
    # of the same daily net-return series used in the volatility denominator.
    sharpe=float(r.mean()*252/vol) if vol>0 else np.nan
    return {'Annualised Return':ann,'Annualised Volatility':vol,'Sharpe Ratio':sharpe,
            'Maximum Drawdown':(wealth/wealth.cummax()-1).min(),'Expected Shortfall 95%':-historical_es(r),
            'Annual Turnover':np.nan if turnover is None else pd.Series(turnover).mean()*252,'Terminal Wealth':wealth.iloc[-1]}


def scenario_paths(window,horizon):
    """Construct genuine adjacent historical paths without circular wrapping.

    A 60-month window and a two-period horizon therefore produce 59 paths:
    months 1--2, 2--3, ..., 59--60.  The last observation is never joined to
    the first, because that artificial transition has no chronological basis.
    """
    x=window.to_numpy();t,n=x.shape
    if horizon < 1 or t < horizon:
        raise ValueError('The scenario window must contain at least H observations.')
    return np.stack([x[s:s+horizon] for s in range(t-horizon+1)])


def scenario_probabilities(observations, weighting='equal', half_life_months=24.):
    """Return chronological probabilities for the historical scenarios.

    Equal weighting reproduces the dissertation's principal specification.
    ``exponential`` retains the full rolling window but halves an observation's
    weight every ``half_life_months`` months, with the newest month receiving
    the greatest weight.  The half-life is expressed at the monthly frequency
    of the scenario panel rather than borrowed from a daily EWMA convention.
    """
    observations = int(observations if np.isscalar(observations) else len(observations))
    if observations == 0:
        raise ValueError('Historical scenario window cannot be empty.')
    if weighting == 'equal':
        return np.repeat(1./observations, observations)
    if weighting != 'exponential':
        raise ValueError(f'Unknown scenario weighting: {weighting}')
    if half_life_months <= 0:
        raise ValueError('scenario_half_life_months must be positive.')
    ages = np.arange(observations-1, -1, -1, dtype=float)
    probabilities = np.power(.5, ages/float(half_life_months))
    return probabilities/probabilities.sum()


def learned_recovery_thresholds(assets, start='2008-01-01', end='2017-12-31'):
    """Asset recovery thresholds estimated only from the calibration block."""
    train=DAILY.loc[start:end,assets];rows=[]
    for asset in assets:
        r=train[asset];es63=r.rolling(63).apply(historical_es,raw=False)
        m20=(1+r).rolling(20).apply(np.prod,raw=True)-1;m63=(1+r).rolling(63).apply(np.prod,raw=True)-1
        rows.append({'Asset':asset,'ES63 ceiling':es63.quantile(.60),'Momentum20 floor':m20.quantile(.40),'Momentum63 floor':m63.quantile(.40)})
    return pd.DataFrame(rows).set_index('Asset')


def soft_scores(hist,training_thresholds):
    scores=[]
    for asset in hist.columns:
        r=hist[asset].dropna()
        if len(r)<63:scores.append(.5);continue
        es=historical_es(r.tail(63));m20=(1+r.tail(20)).prod()-1;m63=(1+r.tail(63)).prod()-1
        th=training_thresholds.loc[asset]
        es_scale=max(th['ES63 ceiling']*.30,.005);m20_scale=max(abs(th['Momentum20 floor'])*.50,.02);m63_scale=max(abs(th['Momentum63 floor'])*.50,.04)
        s_es=1/(1+np.exp(np.clip((es-th['ES63 ceiling'])/es_scale,-20,20)))
        s20=1/(1+np.exp(np.clip(-(m20-th['Momentum20 floor'])/m20_scale,-20,20)))
        s63=1/(1+np.exp(np.clip(-(m63-th['Momentum63 floor'])/m63_scale,-20,20)))
        scores.append(.45*s_es+.30*s20+.25*s63)
    return np.asarray(scores)


def calibration_targets(assets, start='2008-01-01', end='2017-12-31'):
    """Equal-weight references computed only from the requested calibration block."""
    r = DAILY.loc[start:end, assets].mean(axis=1).dropna()
    if r.empty:
        raise ValueError(f'No calibration observations between {start} and {end}.')
    wealth = (1+r).cumprod()
    ann = wealth.iloc[-1]**(252/len(r))-1
    return {'return': float(ann), 'vol': float(r.std()*np.sqrt(252)),
            'es': float(historical_es(r)),
            'drawdown': float(abs((wealth/wealth.cummax()-1).min()))}


def update_feedback(gamma, lam_base, kappa, recent, recent_turn, targets, cfg):
    """Causal multiplicative controller update from realised measurements."""
    if len(recent) < cfg['feedback_window']:
        return gamma, lam_base, kappa, {}
    rr = pd.Series(recent[-cfg['feedback_window']:])
    wealth = (1+rr).cumprod()
    ann = wealth.iloc[-1]**(252/len(rr))-1
    vol = rr.std()*np.sqrt(252)
    es = historical_es(rr)
    dd = abs((wealth/wealth.cummax()-1).min())
    ann_turn = float(np.mean(recent_turn[-cfg['feedback_window']:])*252)
    er = (targets['return']-ann)/max(abs(targets['return']), .02)
    ees = (es-targets['es'])/max(targets['es'], .005)
    evol = (vol-targets['vol'])/max(targets['vol'], .02)
    edd = max(0., dd-cfg['drawdown_limit'])/cfg['drawdown_limit']
    eturn = (ann_turn-cfg['target_turnover'])/cfg['target_turnover']
    h = cfg['feedback_step']
    # Return feedback is one-sided: a shortfall may raise the return reward,
    # but a strong trailing period does not drive it below its designed base.
    gamma = float(np.clip(gamma*np.exp(h*cfg['return_gain']*(max(0.,er)-.5*edd)),
                          cfg['gamma_min'], cfg['gamma_max']))
    lam_base = float(np.clip(lam_base*np.exp(h*(cfg['es_gain']*ees+.5*evol+
                                                    cfg['drawdown_gain']*edd)),
                             cfg['lambda_min'], cfg['lambda_max']))
    kappa = float(np.clip(kappa*np.exp(h*cfg['turnover_gain']*eturn),
                          cfg['kappa_min'], cfg['kappa_max']))
    return gamma, lam_base, kappa, {'return_error':er, 'es_error':ees,
                                    'vol_error':evol, 'drawdown_error':edd,
                                    'turnover_error':eturn}


def solve_wealth_mpc(window, previous_risky, previous_cash, capacity,
                     current_drawdown, gamma, lam_base, kappa, cfg):
    """Two-period SCA with scenario wealth, peaks and soft drawdown constraints."""
    paths = scenario_paths(window, cfg['horizon']); S, H, n = paths.shape
    scenario_probability = scenario_probabilities(
        S, cfg['scenario_weighting'], cfg['scenario_half_life_months'])
    recent_weights = np.exp(np.linspace(-3, 0, len(window)))
    mu_recent = np.average(window.to_numpy(), axis=0, weights=recent_weights)
    mu_long = MONTHLY.loc['2008':window.index.max(), window.columns].mean().to_numpy()
    mu = cfg['mean_shrinkage']*mu_long+(1-cfg['mean_shrinkage'])*mu_recent
    d = abs(min(current_drawdown, 0.))
    # A state-dependent ceiling prevents CVaR from turning the normal portfolio
    # into a permanent cash strategy, while releasing that ceiling as realised
    # drawdown consumes the cushion.  This is continuous, not a binary gate.
    if d <= cfg['portfolio_warning']:
        cash_ceiling = .40
    elif d < cfg['portfolio_action']:
        cash_ceiling = .40 + .35*(d-cfg['portfolio_warning'])/(cfg['portfolio_action']-cfg['portfolio_warning'])
    else:
        cash_ceiling = 1.0
    # The asset-capacity layer can make a lower cash ceiling infeasible.  Cash
    # must be allowed to absorb any allocation that the current risky-asset
    # capacities cannot hold; this coordinates the two constraint layers
    # without forcing a post-solver override.
    minimum_feasible_cash = max(0.0, 1.0-cfg['max_weight']*float(np.sum(capacity)))
    cash_ceiling = min(1.0, max(cash_ceiling, minimum_feasible_cash))
    cushion = max(cfg['drawdown_limit']-d, cfg['drawdown_epsilon'])
    # Nystrup-style realised-drawdown risk-aversion multiplier.
    lam = float(np.clip(lam_base*cfg['drawdown_limit']/cushion,
                        cfg['lambda_min'], cfg['lambda_max']))
    current_wealth = 1-d  # historical peak is normalised to one
    anchor = np.zeros((S, H))
    first_solution = None
    exact_violation = np.nan
    for iteration in range(cfg['sca_iterations']):
        w = cp.Variable((H, n)); cash = cp.Variable(H, nonneg=True)
        slack = cp.Variable((S, H), nonneg=True)
        terms, cons = [], []
        prev = cp.hstack([previous_risky, previous_cash])
        affine_wealth = []
        for h in range(H):
            full = cp.hstack([w[h], cash[h]])
            turn = .5*cp.norm1(full-prev)
            rh = paths[:, h, :]@w[h]  # forecast cash return set to zero conservatively
            if h == 0:
                wh = current_wealth*(1+rh)
            else:
                r0 = paths[:, 0, :]@w[0]
                # First-order expansion of (1+r0)(1+r1) at scenario anchors.
                wh = current_wealth*(1+r0+rh+cp.multiply(anchor[:,1],r0)+
                                     cp.multiply(anchor[:,0],rh)-anchor[:,0]*anchor[:,1])
            affine_wealth.append(wh)
            peak = cp.Variable(S)
            # Running peak includes the historical peak (normalised to one)
            # and every forecast wealth value observed up to step h.
            cons += [peak >= 1, peak >= wh]
            cons += [peak >= prior_wealth for prior_wealth in affine_wealth[:-1]]
            cons += [
                     wh >= (1-cfg['drawdown_limit'])*peak-slack[:,h],
                     w[h] >= 0, w[h] <= cfg['max_weight']*capacity,
                     cp.sum(w[h])+cash[h] == 1, cash[h] <= cash_ceiling]
            loss = 1-wh
            z = cp.Variable(); u = cp.Variable(S, nonneg=True)
            cvar = z+(scenario_probability@u)/(1-cfg['alpha'])
            cons += [u >= loss-z]
            terms.append(lam*cvar-gamma*(mu@w[h])+2*kappa*turn+
                         cfg['drawdown_penalty']*cp.sum(slack[:,h])/S+.02*cash[h])
            prev = full
        problem = cp.Problem(cp.Minimize(cp.sum(terms)), cons)
        solved = False
        for solver in (cp.CLARABEL, cp.SCS):
            try:
                if solver == cp.SCS:
                    problem.solve(solver=solver, warm_start=True, verbose=False,
                                  eps=1e-6, max_iters=50_000)
                else:
                    problem.solve(solver=solver, warm_start=True, verbose=False)
                if problem.status in {'optimal','optimal_inaccurate'}:
                    solved = True; break
            except Exception:
                pass
        if not solved:
            del problem, w, cash, slack, terms, cons
            gc.collect()
            break
        wv = np.maximum(np.asarray(w.value), 0); cv = np.maximum(np.asarray(cash.value), 0)
        for h in range(H):
            tot = wv[h].sum()+cv[h]
            wv[h] /= tot; cv[h] /= tot
        r0_exact = paths[:,0,:]@wv[0]; r1_exact = paths[:,1,:]@wv[1]
        exact_w1 = current_wealth*(1+r0_exact)
        exact_w2 = exact_w1*(1+r1_exact)
        peak1 = np.maximum(1, exact_w1); peak2 = np.maximum(peak1, exact_w2)
        exact_violation = float(max(np.maximum((1-cfg['drawdown_limit'])*peak1-exact_w1,0).max(),
                                    np.maximum((1-cfg['drawdown_limit'])*peak2-exact_w2,0).max()))
        new_anchor = np.column_stack([r0_exact, r1_exact])
        anchor_change = float(np.max(np.abs(new_anchor-anchor)))
        converged = anchor_change < cfg['sca_tolerance']
        first_solution = (wv[0], float(cv[0]), float(np.mean(slack.value)),
                          lam, exact_violation, iteration+1, converged,
                          anchor_change, S)
        del problem, w, cash, slack, terms, cons
        gc.collect()
        if converged:
            break
        anchor = new_anchor
    if first_solution is None:
        return (previous_risky.copy(), previous_cash, np.nan, lam, np.nan, 0,
                False, np.nan, S)
    return first_solution


def solve_minimum_variance(window, previous_risky, max_weight):
    """Long-only, fully invested rolling minimum-variance benchmark."""
    n = window.shape[1]
    covariance = np.cov(window.to_numpy(), rowvar=False)
    covariance = np.atleast_2d(covariance) + np.eye(n) * 1e-8
    w = cp.Variable(n)
    problem = cp.Problem(
        cp.Minimize(cp.quad_form(w, cp.psd_wrap(covariance))),
        [w >= 0, w <= max_weight, cp.sum(w) == 1],
    )
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            if solver == cp.SCS:
                problem.solve(solver=solver, warm_start=True, verbose=False,
                              eps=1e-6, max_iters=50_000)
            else:
                problem.solve(solver=solver, warm_start=True, verbose=False)
            if problem.status in {'optimal', 'optimal_inaccurate'}:
                value = np.maximum(np.asarray(w.value).reshape(-1), 0)
                return value / value.sum(), True
        except Exception:
            pass
    return previous_risky.copy(), False


def simulate(start, end, cfg=None, universe=None, strategy='online_feedback'):
    """Run one strategy with causal daily accounting and one-day execution lag.

    ``online_feedback`` and ``fixed_cvar`` use the integrated daily path-control
    layer. Equal-weight and minimum-variance comparators retain their simple
    monthly target rules and share only the data, timing, cash-yield convention
    and proportional transaction-cost accounting.  Every close-t signal is
    queued and implemented before the close-to-close return for t+1 is earned;
    no strategy can trade on the same return used to generate its instruction.
    """
    assets = list(ASSETS if universe is None else universe); n = len(assets)
    cfg = {**BASE, **(cfg or {})}
    if n == 2: cfg['max_weight'] = .80
    controlled = strategy in {'online_feedback', 'fixed_cvar'}
    adaptive = strategy == 'online_feedback'
    if strategy not in {'online_feedback', 'fixed_cvar', 'equal_weight', 'minimum_variance'}:
        raise ValueError(f'Unknown strategy: {strategy}')
    daily = DAILY.loc[start:end, assets]
    thresholds = learned_recovery_thresholds(
        assets, cfg['calibration_start'], cfg['calibration_end']) if controlled else None
    targets = calibration_targets(
        assets, cfg['calibration_start'], cfg['calibration_end'])
    month_last = set(pd.Series(daily.index,index=daily.index).groupby(daily.index.to_period('M')).max())
    risky=np.repeat(1/n,n); cash=0.; capacity=np.ones(n)
    price_index=np.ones(n); tp_reference=np.ones(n); hwm=np.ones(n); active=risky>.01
    wealth=peak=1.; recent=[]; recent_turn=[]; rows=[]; weights=[]; events=[]; params=[]
    gamma=cfg['gamma']; lam_base=cfg['lam']; kappa=cfg['kappa']
    pending=None
    for date,rrow in daily.iterrows():
        # Implement only an instruction formed from information available at
        # the preceding close.  Transaction cost is charged on the execution
        # date and the post-trade allocation earns that day's close-to-close
        # return.  This common lag also applies to monthly comparators.
        turn=0.
        if pending is not None:
            desired=np.asarray(pending['risky'],dtype=float)
            desired_cash=float(pending['cash'])
            old=np.r_[risky,cash]; new=np.r_[desired,desired_cash]
            turn=float(.5*np.abs(new-old).sum())
            exited=(risky>.01)&(desired<=.01)
            entered=(risky<=.01)&(desired>.01)
            active[exited]=False
            tp_reference[entered]=price_index[entered]
            hwm[entered]=price_index[entered]
            active[entered]=True
            for i in pending['take_indices']:
                tp_reference[i]=price_index[i]
            for event in pending['events']:
                events.append({'Date':date,**event})
            risky,cash=desired,desired_cash
            pending=None

        rvec=rrow.to_numpy(); cr=float(CASH_DAILY_RETURN.asof(date)) if date>=CASH_DAILY_RETURN.index.min() else 0.
        beginning_risky=risky.copy(); beginning_cash=float(cash)
        gross=float(risky@rvec+cash*cr)
        net=gross-turn*cfg['transaction_cost_bps']/10000
        wealth*=1+net; peak=max(peak,wealth)
        price_index*=1+rvec
        values=risky*(1+rvec); cash_value=cash*(1+cr); total=values.sum()+cash_value
        marked=values/total; marked_cash=cash_value/total; held=marked>.01
        entered=held&(~active); tp_reference[entered]=price_index[entered]; hwm[entered]=price_index[entered]; active[entered]=True
        active[(marked<=.01)&active]=False
        hwm[held]=np.maximum(hwm[held],price_index[held]); asset_dd=np.where(held,price_index/hwm-1,0)
        gain=np.where(held,price_index/tp_reference-1,0)
        port_dd=wealth/peak-1
        raw = soft_scores(DAILY.loc[:date,assets].tail(126),thresholds) if controlled else np.ones(n)
        if controlled:
            capacity=(1-cfg['recovery_speed'])*capacity+cfg['recovery_speed']*raw
        stop=(marked>=.05)&(asset_dd<=-cfg['stop_loss']) if controlled else np.zeros(n,dtype=bool)
        if controlled:
            capacity[stop]=0
        desired=marked.copy(); desired_cash=marked_cash; slack=np.nan; lam_applied=np.nan; exact_violation=np.nan; sca_n=0
        sca_converged=False; anchor_change=np.nan; scenario_count=np.nan
        feedback_errors={}
        execute=date in month_last
        if execute:
            window=MONTHLY.loc[:date.to_period('M').to_timestamp('M'),assets].tail(cfg['lookback'])
            if adaptive:
                gamma,lam_base,kappa,feedback_errors=update_feedback(
                    gamma,lam_base,kappa,recent,recent_turn,targets,cfg)
            if strategy in {'online_feedback','fixed_cvar'}:
                (desired,desired_cash,slack,lam_applied,exact_violation,sca_n,
                 sca_converged,anchor_change,scenario_count)=solve_wealth_mpc(
                    window,marked,marked_cash,capacity,port_dd,gamma,lam_base,kappa,cfg)
            elif strategy == 'equal_weight':
                desired=np.repeat(1/n,n); desired_cash=0.; sca_n=1
            elif strategy == 'minimum_variance':
                desired,solved=solve_minimum_variance(window,marked,cfg['max_weight'])
                desired_cash=0.; sca_n=int(solved)
        if controlled:
            desired[stop]=0
        pending_events=[]
        for i in np.where(stop)[0]:
            pending_events.append({'Signal Date':date,'Asset':assets[i],
                                   'Event':f"{100*cfg['stop_loss']:g}% stop",
                                   'Signal':asset_dd[i]})
        take=(marked>=.05)&(gain>=cfg['take_profit'])&(~stop) if controlled else np.zeros(n,dtype=bool)
        for i in np.where(take)[0]:
            desired[i]=min(desired[i],marked[i]*(1-cfg['take_profit_fraction']))
            pending_events.append({'Signal Date':date,'Asset':assets[i],
                                   'Event':f"{100*cfg['take_profit_fraction']:g}% take profit",
                                   'Signal':gain[i]})
        cap=1.; d=abs(min(port_dd,0)); w0=cfg['portfolio_warning']; a=cfg['portfolio_action']; limit=cfg['portfolio_limit']
        ea=cfg['portfolio_action_exposure']; el=cfg['portfolio_limit_exposure']
        if controlled:
            if d>w0:
                cap=1-(1-ea)*(d-w0)/(a-w0) if d<a else (el+(ea-el)*(limit-d)/(limit-a) if d<limit else el)
            if cfg['portfolio_soft_recovery'] and d>=a:
                allowance=min(cfg['portfolio_recovery_max'],el+cfg['portfolio_recovery_scale']*max(0.,float(raw.mean())-cfg['portfolio_recovery_threshold']))
                cap=max(cap,allowance)
            if desired.sum()>cap: desired*=cap/desired.sum()
        desired_cash=1-desired.sum(); old=np.r_[marked,marked_cash]; new=np.r_[desired,desired_cash]
        prospective_turn=float(.5*np.abs(new-old).sum())
        if controlled and prospective_turn<cfg['no_trade_band'] and not stop.any():
            pending_events=[]
            prospective_turn=0.
        if prospective_turn>1e-12:
            pending={'risky':desired.copy(),'cash':float(desired_cash),
                     'events':pending_events,
                     'take_indices':list(np.where(take)[0])}
        risky,cash=marked,marked_cash
        recent.append(net); recent_turn.append(turn)
        rows.append({'Date':date,'Return':net,'Wealth':wealth,'Drawdown':wealth/peak-1,'Turnover':turn,'Cash':cash,
                     'gamma':gamma,'lambda_base':lam_base,'lambda_applied':lam_applied,'kappa':kappa,
                     'Forecast exact DD violation':exact_violation,'MPC slack':slack,'SCA iterations':sca_n,
                     'SCA converged':sca_converged,'SCA anchor change':anchor_change,
                     'Scenario count':scenario_count,
                     **{f'Beginning weight: {a}':beginning_risky[i]
                        for i,a in enumerate(assets)},
                     'Beginning weight: Cash':beginning_cash})
        weights.append(pd.Series(np.r_[risky,cash],index=assets+['Cash'],name=date))
        if execute: params.append({'Date':date,'gamma':gamma,'lambda_base':lam_base,'lambda_applied':lam_applied,
                                   'kappa':kappa,'Exact DD violation':exact_violation,'SCA iterations':sca_n,
                                   'SCA converged':sca_converged,'SCA anchor change':anchor_change,
                                   'Scenario count':scenario_count,**feedback_errors})
    return pd.DataFrame(rows).set_index('Date'),pd.DataFrame(weights),pd.DataFrame(events),pd.DataFrame(params).set_index('Date')


STRATEGY_SPECS = [
    ('Traditional Equal Weight', 'traditional_equal_weight', ASSETS[:2], 'equal_weight'),
    ('Traditional Minimum Variance', 'traditional_minimum_variance', ASSETS[:2], 'minimum_variance'),
    ('Equal Weight', 'equal_weight', ASSETS, 'equal_weight'),
    ('Minimum Variance', 'minimum_variance', ASSETS, 'minimum_variance'),
    ('Fixed Feedback CVaR - All Assets', 'fixed_feedback_cvar_all_assets', ASSETS, 'fixed_cvar'),
    ('Online-Feedback Scenario-Wealth Adaptive CVaR - All Assets', 'final_all_assets', ASSETS, 'online_feedback'),
    ('Online-Feedback Scenario-Wealth Adaptive CVaR - Traditional', 'traditional', ASSETS[:2], 'online_feedback'),
    ('Online-Feedback Scenario-Wealth Adaptive CVaR - Alternatives Only', 'alternatives_only', ASSETS[2:], 'online_feedback'),
]

TABLE_LABELS = {
    'Traditional Equal Weight': 'Traditional equal weight',
    'Traditional Minimum Variance': 'Traditional minimum variance',
    'Equal Weight': 'All-asset equal weight',
    'Minimum Variance': 'All-asset minimum variance',
    'Fixed Feedback CVaR - All Assets': 'Fixed-feedback CVaR - all assets',
    'Online-Feedback Scenario-Wealth Adaptive CVaR - All Assets': 'Online feedback - all assets',
    'Online-Feedback Scenario-Wealth Adaptive CVaR - Traditional': 'Online feedback - traditional',
    'Online-Feedback Scenario-Wealth Adaptive CVaR - Alternatives Only': 'Online feedback - alternatives only',
}


def excess_sharpe(r):
    r = pd.Series(r).dropna()
    rf = CASH_DAILY_RETURN.reindex(r.index, method='ffill')
    excess = r-rf
    return float(excess.mean()*252/(excess.std()*np.sqrt(252)))


def final_period_statistics(path, events, start='2022-01-01', end='2025-12-31'):
    sample = path.loc[start:end]
    result = metrics(sample.Return, sample.Turnover)
    result['Average Cash'] = float(sample.Cash.mean())
    if len(events):
        event_dates = pd.to_datetime(events.Date, errors='coerce')
        in_period = event_dates.between(start, end)
        result['Stop Events'] = int((events.Event.astype(str).str.endswith('% stop') & in_period).sum())
    else:
        result['Stop Events'] = 0
    result['Excess Sharpe Ratio'] = excess_sharpe(sample.Return)
    result['Average Cash Yield'] = float(CASH_YIELD.loc[start:end].mean()/100)
    return result


def eight_strategy_period_table(paths, events, start, end):
    """Create a like-for-like eight-strategy table for one reporting period.

    Every input path remains the uninterrupted simulation beginning in 2018;
    ``start`` and ``end`` only select observations for performance reporting.
    Both Sharpe measures use daily net returns.  The conventional Sharpe Ratio
    uses a zero risk-free rate, while Excess Sharpe subtracts contemporaneous
    DGS3MO before annualisation.
    """
    rows=[]
    for label, *_ in STRATEGY_SPECS:
        period_stats = final_period_statistics(
            paths[label], events[label], start, end)
        # H3 is a descriptive slice of one uninterrupted path.  Return and
        # terminal wealth are rebased for the subperiod, but drawdown retains
        # the high-water mark inherited from the simulation beginning in 2018.
        period_stats['Maximum Drawdown'] = float(
            paths[label].loc[start:end, 'Drawdown'].min())
        rows.append({
            'Strategy': TABLE_LABELS[label],
            **period_stats
        })
    columns = [
        'Strategy','Annualised Return','Annualised Volatility','Sharpe Ratio',
        'Excess Sharpe Ratio','Maximum Drawdown','Expected Shortfall 95%',
        'Annual Turnover','Average Cash','Terminal Wealth'
    ]
    return pd.DataFrame(rows)[columns]


DEVELOPMENT_H_GRID = (0.0025, 0.0050, 0.0100)
DEVELOPMENT_ETA_GRID = (0.0025, 0.0050, 0.0100)
DEVELOPMENT_SCORE_WEIGHTS = {
    'Excess Sharpe Ratio': .30,
    'Annualised Return': .20,
    'Maximum Drawdown': .20,
    'Annual Turnover': .10,
    'Average Cash': .10,
    'Mean Exact DD Violation': .10,
}


def _period_diagnostics(path, parameters, start, end):
    """Metrics used for development selection and final grid robustness.

    Return and drawdown are recomputed within the requested calendar block.
    Exact scenario violations are taken only from optimisation dates in that block.
    """
    sample = path.loc[start:end].copy()
    wealth = (1+sample['Return']).cumprod()
    ann = float(wealth.iloc[-1]**(252/len(sample))-1)
    vol = float(sample['Return'].std()*np.sqrt(252))
    rf = CASH_DAILY_RETURN.reindex(sample.index, method='ffill')
    excess = sample['Return']-rf
    p = parameters.loc[start:end] if len(parameters) else parameters
    exact = pd.to_numeric(p.get('Exact DD violation', pd.Series(dtype=float)),
                          errors='coerce').dropna()
    return {
        'Annualised Return': ann,
        'Annualised Volatility': vol,
        'Excess Sharpe Ratio': float(excess.mean()*252/(excess.std()*np.sqrt(252))),
        'Maximum Drawdown': float((wealth/wealth.cummax()-1).min()),
        'Expected Shortfall 95%': float(sample.loc[
            sample['Return'] <= sample['Return'].quantile(.05), 'Return'].mean()),
        'Annual Turnover': float(sample['Turnover'].mean()*252),
        'Average Cash': float(sample['Cash'].mean()),
        'Mean Exact DD Violation': float(exact.mean()) if len(exact) else np.nan,
        'Maximum Exact DD Violation': float(exact.max()) if len(exact) else np.nan,
    }


def _percentile_rank(series, higher_is_better=True):
    """Deterministic average percentile rank on [0, 1]."""
    # pandas gives the highest percentile to the largest observation when
    # ascending=True and to the smallest observation when ascending=False.
    return series.rank(method='average', pct=True,
                       ascending=higher_is_better)


def run_development_grid(out=None, base_cfg=None,
                         h_grid=DEVELOPMENT_H_GRID,
                         eta_grid=DEVELOPMENT_ETA_GRID):
    """Select h and eta on 2018–2021 and report 2022–2025 sensitivity.

    Every candidate is run causally from January 2018 through December 2025.
    Selection uses only 2018–2021 diagnostics.  The later block is retained only
    as a locked-grid robustness report and cannot affect the selected setting.
    """
    out = Path(out or ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar')
    out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for feedback_step in h_grid:
        for drawdown_penalty in eta_grid:
            cfg=dict(base_cfg or {})
            cfg.update({'feedback_step': float(feedback_step),
                        'drawdown_penalty': float(drawdown_penalty),
                        'portfolio_dd_control': True})
            path, _, _, parameters = simulate(
                '2018-01-01', '2025-12-31', cfg, ASSETS,
                strategy='online_feedback')
            development = _period_diagnostics(
                path, parameters, '2018-01-01', '2021-12-31')
            evaluation = _period_diagnostics(
                path, parameters, '2022-01-01', '2025-12-31')
            row={'feedback_step_h': float(feedback_step),
                 'drawdown_penalty_eta': float(drawdown_penalty)}
            row.update({f'Development {k}':v for k,v in development.items()})
            row.update({f'Evaluation {k}':v for k,v in evaluation.items()})
            rows.append(row)
    grid=pd.DataFrame(rows)
    directions={
        'Excess Sharpe Ratio': True,
        'Annualised Return': True,
        'Maximum Drawdown': True,
        'Annual Turnover': False,
        'Average Cash': False,
        'Mean Exact DD Violation': False,
    }
    grid['Development drawdown feasible'] = (
        grid['Development Maximum Drawdown'] >= -BASE['drawdown_limit'])
    grid['Development score']=0.
    for metric, weight in DEVELOPMENT_SCORE_WEIGHTS.items():
        col=f'Development {metric}'
        # Treat sub-basis-point solver differences as economic ties.  Six
        # decimal places retain economically visible changes in proportions
        # while preventing numerical noise from manufacturing a winner.
        rank=_percentile_rank(grid[col].round(6), directions[metric])
        grid[f'Development rank: {metric}']=rank
        grid['Development score'] += weight*rank
    # Feasibility is a governance screen; score resolves candidates within it.
    # If candidates remain economically tied, retain the central pre-specified
    # values rather than claiming that solver-level noise identifies a winner.
    grid['Distance from central h']=abs(grid['feedback_step_h']-BASE['feedback_step'])
    grid['Distance from central eta']=abs(grid['drawdown_penalty_eta']-BASE['drawdown_penalty'])
    grid=grid.sort_values(
        ['Development drawdown feasible','Development score',
         'Distance from central h','Distance from central eta',
         'feedback_step_h','drawdown_penalty_eta'],
        ascending=[False,False,True,True,True,True], kind='mergesort').reset_index(drop=True)
    grid['Development selection rank']=np.arange(1,len(grid)+1)
    grid['Selected']=grid['Development selection rank'].eq(1)
    grid.to_csv(out/'h_eta_development_grid_and_evaluation_robustness.csv',index=False)
    selected=grid.loc[0]
    locked={'feedback_step':float(selected['feedback_step_h']),
            'drawdown_penalty':float(selected['drawdown_penalty_eta']),
            'portfolio_dd_control':True}
    pd.DataFrame([{
        'Selection period':'2018-01-01 to 2021-12-31',
        'Evaluation period':'2022-01-01 to 2025-12-31',
        **locked,
        'Development score':float(selected['Development score']),
        'Development drawdown feasible':bool(selected['Development drawdown feasible']),
    }]).to_csv(out/'selected_h_eta_configuration.csv',index=False)
    return grid, locked


def run_all_eight(start='2018-01-01', end='2025-12-31', out=None, cfg=None):
    """Generate every dissertation strategy from the same standalone code."""
    out = Path(out or ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar')
    out.mkdir(parents=True, exist_ok=True)
    statistics=[]; paths={}; weights={}; events={}; parameters={}
    for label,stem,assets,strategy in STRATEGY_SPECS:
        path,w,e,p=simulate(start,end,cfg,assets,strategy=strategy)
        paths[label]=path; weights[label]=w; events[label]=e; parameters[label]=p
        path.to_csv(out/f'{stem}_daily_path.csv')
        w.to_csv(out/f'{stem}_weights.csv')
        e.to_csv(out/f'{stem}_events.csv',index=False)
        p.to_csv(out/f'{stem}_parameters.csv')
        statistics.append({'Model':label,**final_period_statistics(path,e)})
    statistics=pd.DataFrame(statistics)
    table6_columns = [
        'Model','Annualised Return','Annualised Volatility','Sharpe Ratio',
        'Excess Sharpe Ratio','Maximum Drawdown','Expected Shortfall 95%',
        'Annual Turnover','Average Cash','Terminal Wealth','Stop Events',
        'Average Cash Yield'
    ]
    statistics=statistics[table6_columns]
    statistics.to_csv(out/'eight_strategy_statistics_2022_2025.csv',index=False)

    inflation_rate_shock = eight_strategy_period_table(
        paths, events, '2022-01-01', '2023-12-31')
    recent_recovery = eight_strategy_period_table(
        paths, events, '2024-01-01', '2025-12-31')
    inflation_rate_shock.to_csv(
        out/'H3_inflation_rate_shock_eight_strategy_statistics.csv', index=False)
    recent_recovery.to_csv(
        out/'H3_recent_recovery_eight_strategy_statistics.csv', index=False)
    return statistics,paths,weights,events,parameters


DR_ALL_ASSET_STRATEGIES = (
    'Equal Weight',
    'Minimum Variance',
    'Fixed Feedback CVaR - All Assets',
    'Online-Feedback Scenario-Wealth Adaptive CVaR - All Assets',
)


def run_diversification_ratio_diagnostic(
        weights=None, start='2022-01-01', end='2025-12-31', out=None):
    """Compute causal rolling diversification ratios for all-asset strategies.

    At each month-end, the diagnostic uses the latest 60 monthly observations
    available at that close and the strategy's actual post-control risky
    weights.  Cash is excluded and risky weights are renormalised to one, so
    the statistic measures diversification within the risky sleeve rather than
    rewarding a strategy mechanically for holding cash.
    """
    out = Path(out or ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar')
    out.mkdir(parents=True, exist_ok=True)
    if weights is None:
        stems={label:stem for label,stem,_,_ in STRATEGY_SPECS}
        weights={
            label:pd.read_csv(out/f'{stems[label]}_weights.csv',index_col=0,
                              parse_dates=True)
            for label in DR_ALL_ASSET_STRATEGIES
        }
    rows=[]
    for label in DR_ALL_ASSET_STRATEGIES:
        actual=weights[label].copy().sort_index()
        sample=actual.loc[start:end]
        decision_dates=(pd.Series(sample.index,index=sample.index)
                        .groupby(sample.index.to_period('M')).max())
        for _,date in decision_dates.items():
            month_end=date.to_period('M').to_timestamp('M')
            window=MONTHLY.loc[:month_end,ASSETS].tail(BASE['lookback'])
            if len(window)<BASE['lookback']:
                continue
            risky=actual.loc[date,ASSETS].astype(float).to_numpy()
            risky_exposure=float(risky.sum())
            if risky_exposure<=1e-12:
                continue
            normalised=risky/risky_exposure
            covariance=np.atleast_2d(np.cov(window.to_numpy(),rowvar=False))
            individual_volatility=np.sqrt(np.maximum(np.diag(covariance),0.))
            portfolio_variance=float(normalised@covariance@normalised)
            if portfolio_variance<=0:
                continue
            ratio=float(normalised@individual_volatility/
                        np.sqrt(portfolio_variance))
            rows.append({
                'Date':date,
                'Strategy':TABLE_LABELS[label],
                'Diversification Ratio':ratio,
                'Risky Exposure':risky_exposure,
                'Cash Weight':float(actual.loc[date,'Cash']),
                'Covariance Lookback (months)':len(window),
            })
    series=pd.DataFrame(rows).sort_values(['Date','Strategy']).reset_index(drop=True)
    summary=(series.groupby('Strategy',sort=False)
             .agg(**{
                 'Average DR':('Diversification Ratio','mean'),
                 'Median DR':('Diversification Ratio','median'),
                 'DR Standard Deviation':('Diversification Ratio','std'),
                 'Minimum DR':('Diversification Ratio','min'),
                 'Maximum DR':('Diversification Ratio','max'),
                 'Average Risky Exposure':('Risky Exposure','mean'),
                 'Month-End Observations':('Diversification Ratio','size'),
             }).reset_index())
    series.to_csv(out/'rolling_ex_ante_diversification_ratio_2022_2025.csv',index=False)
    summary.to_csv(out/'average_ex_ante_diversification_ratio_2022_2025.csv',index=False)
    return summary,series


def run_recency_weighted_cvar_robustness(
        start='2018-01-01', end='2025-12-31', out=None, cfg=None,
        half_life_months=24.):
    """Compare equal and exponentially weighted 60-month CVaR scenarios.

    This is a controlled robustness comparison for the all-asset online-
    feedback strategy.  Every setting other than historical-scenario
    probability is held fixed.  The exponential half-life is pre-specified
    and is not selected using the 2022--2025 evaluation results.
    """
    out = Path(out or ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar')
    out.mkdir(parents=True, exist_ok=True)
    common = dict(cfg or {})
    specifications = [
        ('Equal-weighted 60-month CVaR', 'equal', None),
        (f'Recency-weighted 60-month CVaR ({half_life_months:g}m half-life)',
         'exponential', float(half_life_months)),
    ]
    comparison=[]; runs={}
    for label, weighting, half_life in specifications:
        run_cfg={**common, 'lookback':60, 'scenario_weighting':weighting}
        if half_life is not None:
            run_cfg['scenario_half_life_months']=half_life
        path,weights,events,parameters=simulate(
            start,end,run_cfg,ASSETS,strategy='online_feedback')
        runs[label]=(path,weights,events,parameters)
        stem='recency_weighted_cvar' if weighting == 'exponential' else 'equal_weighted_cvar_robustness_baseline'
        path.to_csv(out/f'{stem}_daily_path.csv')
        weights.to_csv(out/f'{stem}_weights.csv')
        events.to_csv(out/f'{stem}_events.csv',index=False)
        parameters.to_csv(out/f'{stem}_parameters.csv')
        for period,period_start,period_end in [
                ('Development','2018-01-01','2021-12-31'),
                ('Evaluation','2022-01-01','2025-12-31')]:
            diagnostics=_period_diagnostics(
                path,parameters,period_start,period_end)
            comparison.append({
                'Specification':label,'Period':period,
                'Scenario weighting':weighting,
                'Scenario half-life (months)':half_life,
                **diagnostics})
    comparison=pd.DataFrame(comparison)
    comparison.to_csv(
        out/'recency_weighted_cvar_comparison_2018_2025.csv',index=False)
    evaluation=(comparison.loc[comparison['Period'].eq('Evaluation')]
                .set_index('Scenario weighting').select_dtypes('number'))
    delta=(evaluation.loc['exponential']-evaluation.loc['equal']).rename(
        'Recency weighted minus equal weighted')
    delta.to_csv(out/'recency_weighted_cvar_evaluation_differences.csv',header=True)

    scenario_count=60-BASE['horizon']+1
    probabilities=scenario_probabilities(
        scenario_count,'exponential',half_life_months)
    weight_profile=pd.DataFrame({
        'Age (months)':np.arange(scenario_count-1,-1,-1),
        'Equal probability':np.repeat(1/scenario_count,scenario_count),
        'Recency-weighted probability':probabilities})
    weight_profile.to_csv(
        out/'recency_weighted_cvar_scenario_weight_profile.csv',index=False)
    pd.DataFrame([{
        'Lookback months':60,
        'Genuine adjacent two-period paths':scenario_count,
        'CVaR confidence':BASE['alpha'],
        'Recency weighting':'exponential',
        'Half-life months':float(half_life_months),
        'Newest-month probability':float(probabilities[-1]),
        'Oldest-month probability':float(probabilities[0]),
        'Effective scenario count':float(1/np.square(probabilities).sum()),
        'Selection rule':'Pre-specified; not selected on 2022-2025 outcomes',
    }]).to_csv(out/'recency_weighted_cvar_configuration.csv',index=False)

    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(9.2,7.2),sharex=True,facecolor='white')
    colours={'equal':'#7B5AA6','exponential':'#173F5F'}
    for label,weighting,_ in specifications:
        path=runs[label][0].loc['2022':'2025']
        wealth=(1+path['Return']).cumprod()
        drawdown=wealth/wealth.cummax()-1
        short='Equal-weighted CVaR' if weighting == 'equal' else 'Recency-weighted CVaR'
        axes[0].plot(wealth.index,wealth,label=short,color=colours[weighting],lw=2)
        axes[1].plot(drawdown.index,drawdown,label=short,color=colours[weighting],lw=2)
    axes[0].set_title('60-Month Historical CVaR Weighting Robustness',loc='left',weight='bold')
    axes[0].set_ylabel('Growth of 1')
    axes[1].set_ylabel('Drawdown')
    axes[1].axhline(-BASE['drawdown_limit'],color='#7F1D1D',ls=':',lw=1.1,
                    label='10% reference')
    for ax in axes:
        ax.grid(False);ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,loc='best')
    fig.tight_layout()
    fig.savefig(out/'figure_recency_weighted_cvar_robustness.png',dpi=300,
                bbox_inches='tight',facecolor='white')
    plt.close(fig)
    return comparison,runs,weight_profile


def run_gfc_exclusion_calibration_robustness(
        start='2018-01-01', end='2025-12-31', out=None, cfg=None):
    """Test whether the controlled-strategy results depend on GFC calibration.

    The principal 2008--2017 calibration is compared with a 2010--2017
    calibration that excludes the Global Financial Crisis.  Only the
    universe-level return/volatility/ES references and the asset-level
    recovery thresholds change.  The expanding expected-return mean continues
    to begin in 2008, and every optimisation, execution and cost setting is
    held fixed.  This isolates calibration-window sensitivity without turning
    the model into a crisis classifier.
    """
    out = Path(out or ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar')
    robustness_out = out/'gfc_exclusion_calibration_robustness'
    robustness_out.mkdir(parents=True, exist_ok=True)
    common = dict(cfg or {})
    specifications = [
        ('Primary crisis-inclusive calibration', '2008-01-01', '2017-12-31'),
        ('GFC-exclusion calibration', '2010-01-01', '2017-12-31'),
    ]
    controlled_specs = [spec for spec in STRATEGY_SPECS
                        if spec[3] in {'fixed_cvar','online_feedback'}]
    rows=[]; target_rows=[]; runs={}
    for calibration_label, calibration_start, calibration_end in specifications:
        run_cfg={**common,
                 'calibration_start':calibration_start,
                 'calibration_end':calibration_end}
        specification_stem = ('primary_2008_2017' if calibration_start.startswith('2008')
                              else 'gfc_exclusion_2010_2017')
        for label, stem, assets, strategy in controlled_specs:
            path,weights,events,parameters=simulate(
                start,end,run_cfg,assets,strategy=strategy)
            runs[(calibration_label,label)]=(path,weights,events,parameters)
            export_stem=f'{specification_stem}_{stem}'
            path.to_csv(robustness_out/f'{export_stem}_daily_path.csv')
            weights.to_csv(robustness_out/f'{export_stem}_weights.csv')
            events.to_csv(robustness_out/f'{export_stem}_events.csv',index=False)
            parameters.to_csv(robustness_out/f'{export_stem}_parameters.csv')
            stats=final_period_statistics(path,events,'2022-01-01','2025-12-31')
            evaluation_parameters=parameters.loc['2022':'2025'] if len(parameters) else parameters
            rows.append({
                'Calibration specification':calibration_label,
                'Calibration start':calibration_start,
                'Calibration end':calibration_end,
                'Strategy':TABLE_LABELS[label],
                **stats,
                'Average gamma':float(evaluation_parameters['gamma'].mean()),
                'Average lambda base':float(evaluation_parameters['lambda_base'].mean()),
                'Average lambda applied':float(evaluation_parameters['lambda_applied'].mean()),
                'Average kappa':float(evaluation_parameters['kappa'].mean()),
            })
        for universe,assets in [
                ('All assets',ASSETS),('Traditional',ASSETS[:2]),
                ('Alternatives only',ASSETS[2:])]:
            targets=calibration_targets(assets,calibration_start,calibration_end)
            target_rows.append({
                'Calibration specification':calibration_label,
                'Calibration start':calibration_start,
                'Calibration end':calibration_end,
                'Universe':universe,
                'Return reference':targets['return'],
                'Volatility reference':targets['vol'],
                'Expected Shortfall reference':targets['es'],
                'Calibration-period maximum drawdown (diagnostic only)':targets['drawdown'],
            })
    comparison=pd.DataFrame(rows)
    comparison.to_csv(
        robustness_out/'gfc_exclusion_calibration_strategy_comparison_2022_2025.csv',
        index=False)
    targets=pd.DataFrame(target_rows)
    targets.to_csv(
        robustness_out/'gfc_exclusion_calibration_reference_comparison.csv',
        index=False)

    principal_label='Online-Feedback Scenario-Wealth Adaptive CVaR - All Assets'
    main=(comparison.loc[comparison['Strategy'].eq(TABLE_LABELS[principal_label])]
          .set_index('Calibration specification'))
    numeric=main.select_dtypes('number')
    delta=(numeric.loc['GFC-exclusion calibration']-
           numeric.loc['Primary crisis-inclusive calibration'])
    delta.rename('GFC-exclusion minus primary').to_csv(
        robustness_out/'gfc_exclusion_calibration_main_model_differences.csv',
        header=True)

    # Confirm that parameterising the original dates has not changed the saved
    # principal path.  This is a deterministic implementation audit, not an
    # economic robustness claim.
    saved_path_file=out/'final_all_assets_daily_path.csv'
    audit={
        'Check':'Fresh primary-calibration run versus saved principal path',
        'Saved path available':saved_path_file.exists(),
        'Maximum absolute daily-return difference':np.nan,
        'Maximum absolute weight difference':np.nan,
    }
    primary_run=runs[('Primary crisis-inclusive calibration',principal_label)]
    if saved_path_file.exists():
        saved_path=pd.read_csv(saved_path_file,index_col=0,parse_dates=True)
        common_dates=saved_path.index.intersection(primary_run[0].index)
        audit['Maximum absolute daily-return difference']=float(
            np.max(np.abs(saved_path.loc[common_dates,'Return']-
                          primary_run[0].loc[common_dates,'Return'])))
        saved_weights=pd.read_csv(out/'final_all_assets_weights.csv',index_col=0,
                                  parse_dates=True)
        common_weight_dates=saved_weights.index.intersection(primary_run[1].index)
        audit['Maximum absolute weight difference']=float(np.max(np.abs(
            saved_weights.loc[common_weight_dates].to_numpy()-
            primary_run[1].loc[common_weight_dates].to_numpy())))
    pd.DataFrame([audit]).to_csv(
        robustness_out/'gfc_exclusion_calibration_reproduction_audit.csv',
        index=False)

    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(9.2,7.2),sharex=True,facecolor='white')
    colours={'Primary crisis-inclusive calibration':'#173F5F',
             'GFC-exclusion calibration':'#C47F17'}
    for calibration_label,_,_ in specifications:
        path=runs[(calibration_label,principal_label)][0].loc['2022':'2025']
        wealth=(1+path['Return']).cumprod()
        drawdown=wealth/wealth.cummax()-1
        axes[0].plot(wealth.index,wealth,label=calibration_label,
                     color=colours[calibration_label],lw=2)
        axes[1].plot(drawdown.index,drawdown,label=calibration_label,
                     color=colours[calibration_label],lw=2)
    axes[0].set_title('GFC-Exclusion Calibration Robustness',loc='left',weight='bold')
    axes[0].set_ylabel('Growth of 1')
    axes[1].set_ylabel('Drawdown')
    axes[1].axhline(-BASE['drawdown_limit'],color='#7F1D1D',ls=':',lw=1.1,
                    label='10% reference')
    for ax in axes:
        ax.grid(False);ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,loc='best')
    fig.tight_layout()
    fig.savefig(robustness_out/'figure_gfc_exclusion_calibration_robustness.png',
                dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    return comparison,targets,runs,delta


def run_leave_one_alternative_out_robustness(
        baseline=None, start='2018-01-01', end='2025-12-31', out=None, cfg=None):
    """Re-estimate the principal model after removing key contributors.

    This test asks whether the all-asset conclusion is carried by one favourable
    exposure.  Gold, broad commodities and natural resources are removed one at
    a time; every remaining model and execution setting is unchanged.
    """
    out=Path(out or ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar')
    rows=[]
    specifications=[('Full all-asset universe',None),('Without gold','Gold'),
                    ('Without broad commodities','Commodity'),
                    ('Without natural resources','Natural_Resources')]
    for label,excluded in specifications:
        if excluded is None and baseline is not None:
            path,weights,events,parameters=baseline
        else:
            assets=[a for a in ASSETS if a != excluded]
            path,weights,events,parameters=simulate(
                start,end,cfg,assets,strategy='online_feedback')
        stats=final_period_statistics(path,events,'2022-01-01','2025-12-31')
        rows.append({'Specification':label,'Excluded asset':excluded,
                     'Number of risky assets':len(ASSETS)-(excluded is not None),**stats})
        stem='full_universe' if excluded is None else f'without_{excluded.lower()}'
        path.to_csv(out/f'leave_one_out_{stem}_daily_path.csv')
        weights.to_csv(out/f'leave_one_out_{stem}_weights.csv')
        events.to_csv(out/f'leave_one_out_{stem}_events.csv',index=False)
        parameters.to_csv(out/f'leave_one_out_{stem}_parameters.csv')
    result=pd.DataFrame(rows)
    result.to_csv(out/'leave_one_alternative_out_robustness_2022_2025.csv',index=False)
    return result


def run_one_at_a_time_parameter_sensitivity(
        start='2018-01-01', end='2025-12-31', out=None, cfg=None):
    """Test the principal model under economically important assumptions."""
    out=Path(out or ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar')
    base=dict(cfg or {})
    specifications=[
        ('Principal specification',{}),
        ('48-month scenario window',{'lookback':48}),
        ('84-month scenario window',{'lookback':84}),
        ('90% CVaR confidence',{'alpha':.90}),
        ('97.5% CVaR confidence',{'alpha':.975}),
        ('8% forecast drawdown reference',{'drawdown_limit':.08}),
        ('12% forecast drawdown reference',{'drawdown_limit':.12}),
        ('6% asset stop-loss',{'stop_loss':.06}),
        ('10% asset stop-loss',{'stop_loss':.10}),
        ('5 bp transaction cost',{'transaction_cost_bps':5}),
        ('20 bp transaction cost',{'transaction_cost_bps':20}),
    ]
    rows=[]
    for label,change in specifications:
        run_cfg={**base,**change}
        path,weights,events,parameters=simulate(
            start,end,run_cfg,ASSETS,strategy='online_feedback')
        stats=final_period_statistics(path,events,'2022-01-01','2025-12-31')
        p=parameters.loc['2022':'2025']
        rows.append({'Specification':label,**change,**stats,
                     'SCA convergence rate':float(p['SCA converged'].mean()),
                     'Mean SCA iterations':float(p['SCA iterations'].mean()),
                     'Maximum exact DD violation':float(p['Exact DD violation'].max())})
    result=pd.DataFrame(rows)
    result.to_csv(out/'one_at_a_time_parameter_sensitivity_2022_2025.csv',index=False)
    return result


def _block_bootstrap_indices(n, block_length, rng):
    starts=np.arange(0,n-block_length+1)
    blocks=[]
    while sum(len(b) for b in blocks)<n:
        s=int(rng.choice(starts));blocks.append(np.arange(s,s+block_length))
    return np.concatenate(blocks)[:n]


def run_paired_block_bootstrap(paths, out=None, replications=2000,
                               block_lengths=(21,63), seed=2026):
    """Paired non-circular moving-block intervals for online minus fixed."""
    out=Path(out or ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar')
    online=paths['Online-Feedback Scenario-Wealth Adaptive CVaR - All Assets'].loc['2022':'2025']
    fixed=paths['Fixed Feedback CVaR - All Assets'].loc['2022':'2025']
    common=online.index.intersection(fixed.index)
    ro=online.loc[common,'Return'].to_numpy();rfixed=fixed.loc[common,'Return'].to_numpy()
    cash=CASH_DAILY_RETURN.reindex(common,method='ffill').to_numpy()
    def vector(r,rf):
        wealth=np.cumprod(1+r);vol=np.std(r,ddof=1)*np.sqrt(252)
        excess=r-rf;exvol=np.std(excess,ddof=1)*np.sqrt(252)
        q=np.quantile(r,.05)
        return np.array([
            wealth[-1]**(252/len(r))-1,
            np.mean(r)*252/vol,
            np.mean(excess)*252/exvol,
            np.min(wealth/np.maximum.accumulate(wealth)-1),
            np.mean(r[r<=q]),
        ])
    names=['Annualised Return','Sharpe Ratio','Excess Sharpe Ratio',
           'Maximum Drawdown','Expected Shortfall 95%']
    observed=vector(ro,cash)-vector(rfixed,cash)
    rows=[];rng=np.random.default_rng(seed)
    for block_length in block_lengths:
        draws=np.empty((replications,len(names)))
        for b in range(replications):
            idx=_block_bootstrap_indices(len(common),block_length,rng)
            draws[b]=vector(ro[idx],cash[idx])-vector(rfixed[idx],cash[idx])
        for j,name in enumerate(names):
            rows.append({'Metric':name,'Block length (trading days)':block_length,
                         'Replications':replications,'Observed online minus fixed':observed[j],
                         'Bootstrap mean difference':float(draws[:,j].mean()),
                         '95% CI lower':float(np.quantile(draws[:,j],.025)),
                         '95% CI upper':float(np.quantile(draws[:,j],.975)),
                         'Share above zero':float(np.mean(draws[:,j]>0))})
    result=pd.DataFrame(rows)
    result.to_csv(out/'paired_moving_block_bootstrap_online_vs_fixed.csv',index=False)
    return result


def run_computational_audit(parameters, out=None):
    """Export SCA, scenario and environment diagnostics for reproducibility."""
    out=Path(out or ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar')
    p=parameters['Online-Feedback Scenario-Wealth Adaptive CVaR - All Assets'].loc['2022':'2025']
    summary=pd.DataFrame([{
        'Optimisation dates':len(p),
        'Genuine adjacent paths per 60-month window':int(p['Scenario count'].mode().iloc[0]),
        'SCA convergence tolerance':BASE['sca_tolerance'],
        'SCA maximum iterations':BASE['sca_iterations'],
        'SCA convergence rate':float(p['SCA converged'].mean()),
        'Mean SCA iterations':float(p['SCA iterations'].mean()),
        'Maximum SCA iterations used':int(p['SCA iterations'].max()),
        'Mean final anchor change':float(p['SCA anchor change'].mean()),
        'Maximum final anchor change':float(p['SCA anchor change'].max()),
        'Mean exact DD violation':float(p['Exact DD violation'].mean()),
        'Maximum exact DD violation':float(p['Exact DD violation'].max()),
    }])
    summary.to_csv(out/'sca_and_scenario_diagnostics_2022_2025.csv',index=False)
    files=[MODEL_INPUTS/'daily_asset_returns_2008_to_2025.csv',
           MODEL_INPUTS/'monthly_returns_2008-01_to_2025-12.csv',
           ROOT/'data'/'DGS3MO_2008_2025.csv',Path(__file__).resolve()]
    file_rows=[]
    for f in files:
        file_rows.append({'File':str(f.relative_to(ROOT)),
                          'SHA256':hashlib.sha256(f.read_bytes()).hexdigest(),
                          'Bytes':f.stat().st_size})
    pd.DataFrame(file_rows).to_csv(out/'reproducibility_file_manifest.csv',index=False)
    packages=[]
    for name in ('numpy','pandas','scipy','cvxpy','clarabel','scs','matplotlib'):
        try: version=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: version='not installed'
        packages.append({'Package':name,'Version':version})
    packages.append({'Package':'Python','Version':platform.python_version()})
    packages.append({'Package':'Platform','Version':platform.platform()})
    pd.DataFrame(packages).to_csv(out/'software_environment_manifest.csv',index=False)
    return summary


def run_h2_allocation_and_contribution(path, weights, out=None,
                                       start='2022-01-01', end='2025-12-31'):
    """Report realised allocation and pre-cost risky-asset contributions."""
    out=Path(out or ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar')
    sample_weights=weights.loc[start:end,ASSETS]
    sample_path=path.loc[start:end]
    returns=DAILY.loc[sample_path.index,ASSETS]
    rows=[]
    for asset in ASSETS:
        beginning=sample_path[f'Beginning weight: {asset}']
        contribution=float((beginning*returns[asset]).sum())
        rows.append({'Asset':asset,
                     'Average actual closing weight':float(sample_weights[asset].mean()),
                     'Share of days above 1%':float((sample_weights[asset]>.01).mean()),
                     'Cumulative arithmetic return contribution':contribution})
    result=pd.DataFrame(rows)
    result.to_csv(out/'H2_actual_allocation_and_return_contribution_2022_2025.csv',index=False)
    return result


def create_dissertation_figures(paths, weights, grid, sensitivity, leave_one_out,
                                 out=None):
    """Create publication-ready figures from the completed corrected runs."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    out=Path(out or ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar')
    colours=['#9CA3AF','#6B7280','#7BA7C9','#2F6FB0','#7B5AA6','#173F5F','#2E7D62','#D89B1D']
    labels=[TABLE_LABELS[x[0]] for x in STRATEGY_SPECS]
    fig,ax=plt.subplots(figsize=(10.2,5.6),facecolor='white')
    for colour,(spec_label,*_) in zip(colours,STRATEGY_SPECS):
        s=paths[spec_label].loc['2022':'2025'];wealth=(1+s['Return']).cumprod()
        ax.plot(wealth.index,wealth,lw=2 if 'All Assets' in spec_label and 'Online' in spec_label else 1.35,
                color=colour,label=TABLE_LABELS[spec_label])
    ax.set_title('Eight-Strategy Comparison: Cumulative Wealth',loc='left',weight='bold')
    ax.set_ylabel('Growth of 1');ax.grid(False);ax.spines[['top','right']].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.legend(frameon=False,ncol=2,fontsize=8,loc='upper left')
    fig.tight_layout();fig.savefig(out/'figure_1_eight_strategy_cumulative_wealth_corrected.png',dpi=300,bbox_inches='tight');plt.close(fig)

    fig,ax=plt.subplots(figsize=(10.2,5.6),facecolor='white')
    for colour,(spec_label,*_) in zip(colours,STRATEGY_SPECS):
        s=paths[spec_label].loc['2022':'2025']
        ax.plot(s.index,s['Drawdown'],lw=2 if 'All Assets' in spec_label and 'Online' in spec_label else 1.35,
                color=colour,label=TABLE_LABELS[spec_label])
    ax.axhline(-.10,color='#B91C1C',ls=':',lw=1.2,label='10% drawdown reference')
    ax.set_title('Eight-Strategy Comparison: Realised Drawdown',loc='left',weight='bold')
    ax.set_ylabel('Drawdown');ax.grid(False);ax.spines[['top','right']].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.legend(frameon=False,ncol=2,fontsize=8,loc='lower right')
    fig.tight_layout();fig.savefig(out/'figure_2_eight_strategy_drawdown_corrected.png',dpi=300,bbox_inches='tight');plt.close(fig)

    main_label='Online-Feedback Scenario-Wealth Adaptive CVaR - All Assets'
    w=weights[main_label].loc['2022':'2025'].rename(columns=lambda x:x.replace('_',' '))
    fig,ax=plt.subplots(figsize=(10.2,5.6),facecolor='white')
    ax.stackplot(w.index,[w[c] for c in w.columns],labels=w.columns,
                 colors=['#2F6FB0','#7BA7C9','#7B5AA6','#4B8B8B','#A56A5D','#D89B1D','#9C7A35','#2E7D62','#C7CDD4'])
    ax.set_ylim(0,1);ax.set_ylabel('Actual portfolio weight')
    ax.set_title('Principal Model: Actual Closing Weights',loc='left',weight='bold')
    ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper center')
    fig.tight_layout();fig.savefig(out/'figure_3_principal_model_weights_corrected.png',dpi=300,bbox_inches='tight');plt.close(fig)

    # Compact robustness figure: parameter settings and leave-one-out tests.
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),facecolor='white')
    axes[0].scatter(sensitivity['Maximum Drawdown']*100,sensitivity['Annualised Return']*100,
                    c=sensitivity['Excess Sharpe Ratio'],cmap='viridis',s=55)
    for _,r in sensitivity.iterrows():
        if r['Specification'] in {'Principal specification','48-month scenario window','84-month scenario window','6% asset stop-loss','20 bp transaction cost'}:
            axes[0].annotate(r['Specification'].replace(' scenario window',' window').replace(' asset stop-loss',' stop'),
                             (r['Maximum Drawdown']*100,r['Annualised Return']*100),fontsize=7,xytext=(4,3),textcoords='offset points')
    axes[0].set_xlabel('Maximum drawdown (%)');axes[0].set_ylabel('Annualised return (%)')
    axes[0].set_title('One-at-a-Time Parameter Sensitivity',loc='left',weight='bold')
    x=np.arange(len(leave_one_out));axes[1].bar(x,leave_one_out['Annualised Return']*100,color=['#173F5F','#D89B1D','#7B5AA6','#2E7D62'])
    short_labels=['Full all-asset\nuniverse','Excl.\ngold','Excl. broad\ncommodities','Excl. natural\nresources']
    axes[1].set_xticks(x,short_labels,rotation=0,fontsize=8)
    axes[1].set_ylabel('Annualised return (%)');axes[1].set_title('Leave-One-Alternative-Out',loc='left',weight='bold')
    for ax in axes:ax.grid(False);ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(out/'figure_4_extended_robustness_corrected.png',dpi=300,bbox_inches='tight');plt.close(fig)


if __name__ == '__main__':
    out=ROOT/'output'/'online_feedback_scenario_wealth_adaptive_cvar';out.mkdir(parents=True,exist_ok=True)
    grid,locked=run_development_grid(out=out)
    statistics,paths,weights,events,parameters=run_all_eight(out=out,cfg=locked)
    print('\nDevelopment selection and evaluation robustness:')
    print(grid.to_string(index=False))
    print('\nEight-strategy results under the locked development-selected setting:')
    print(statistics.to_string(index=False))
    dr_summary,_=run_diversification_ratio_diagnostic(weights=weights,out=out)
    print('\nAverage ex-ante 60-month diversification ratios:')
    print(dr_summary.to_string(index=False))
    gfc_comparison,*_=run_gfc_exclusion_calibration_robustness(
        out=out,cfg=locked)
    print('\nGFC-exclusion calibration robustness:')
    print(gfc_comparison.to_string(index=False))
    main_label='Online-Feedback Scenario-Wealth Adaptive CVaR - All Assets'
    h2=run_h2_allocation_and_contribution(
        paths[main_label],weights[main_label],out=out)
    leave_one_out=run_leave_one_alternative_out_robustness(
        baseline=(paths[main_label],weights[main_label],events[main_label],
                  parameters[main_label]),out=out,cfg=locked)
    sensitivity=run_one_at_a_time_parameter_sensitivity(out=out,cfg=locked)
    bootstrap=run_paired_block_bootstrap(paths,out=out)
    audit=run_computational_audit(parameters,out=out)
    create_dissertation_figures(
        paths,weights,grid,sensitivity,leave_one_out,out=out)
    print('\nH2 realised allocation and contribution:')
    print(h2.to_string(index=False))
    print('\nLeave-one-alternative-out robustness:')
    print(leave_one_out.to_string(index=False))
    print('\nOne-at-a-time parameter sensitivity:')
    print(sensitivity.to_string(index=False))
    print('\nPaired moving-block bootstrap:')
    print(bootstrap.to_string(index=False))
    print('\nComputational audit:')
    print(audit.to_string(index=False))
