import numpy as np
import matplotlib.pyplot as plt
import matplotlib


def thompson_sampling_gaussian_known_variance(mu_true, n, prior_mean, prior_var, reward_var=1.0, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    
    K = len(mu_true)
    mu_star = np.max(mu_true)
    


    counts = np.zeros(K)          
    sum_rewards = np.zeros(K)    
    cumulative_regret = np.zeros(n)
    running_regret = 0.0
    


    for t in range(n):
        # computing posterior 
        posterior_var = 1.0 / (1.0 / prior_var + counts / reward_var)
        posterior_mean = posterior_var * (prior_mean / prior_var + sum_rewards / reward_var)
        
        # sample from posterior and select arm with highest sample
        theta = rng.normal(posterior_mean, np.sqrt(posterior_var))
        arm = np.argmax(theta)



        # pull arm, observe reward
        reward = rng.normal(mu_true[arm], np.sqrt(reward_var))
        
        # update statistics
        counts[arm] += 1
        sum_rewards[arm] += reward
        
        # track regret
        running_regret += mu_star - mu_true[arm]
        cumulative_regret[t] = running_regret
    


    return cumulative_regret


def ucb_algorithm(mu_true, n, reward_var=1.0, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    
    K = len(mu_true)
    mu_star = np.max(mu_true)
    
    counts = np.zeros(K)
    sum_rewards = np.zeros(K)
    


    cumulative_regret = np.zeros(n)
    running_regret = 0.0
    
    for t in range(n):
        if t < K:
            # initialize
            arm = t
        else:
            #compuing ucb
            empirical_means = sum_rewards / counts
            confidence = np.sqrt(2.0 * np.log(t) / counts)
            ucb_indices = empirical_means + confidence

            arm = np.argmax(ucb_indices)
        
        # puul arm
        reward = rng.normal(mu_true[arm], np.sqrt(reward_var))
        
        # updating stats
        counts[arm] += 1
        sum_rewards[arm] += reward
        
        #tracking regret
        running_regret += mu_star - mu_true[arm]
        cumulative_regret[t] = running_regret
    
    return cumulative_regret


def thompson_sampling_frequentist(mu_true, n, reward_var=1.0, rng=None):
    K = len(mu_true)
    prior_mean = np.zeros(K)
    prior_var = 1.0
    return thompson_sampling_gaussian_known_variance(
        mu_true, n, prior_mean, prior_var, reward_var, rng
    )

# part 1 bayseian reget 


def run_part1(seed=42, n_sims=50):
    print("=" * 70)
    print("part 1:bayesian regret of TS")
    print("=" * 70)
    
    K = 10
    horizons = [100, 1000, 10000]
    rng = np.random.default_rng(seed)
    results = {h: {'well_specified': [], 'misspecified': []} for h in horizons}
    
    for h in horizons:
        print(f"\nHorizon n = {h}:")
        for sim in range(n_sims):
            # sample environment
            mu_true = rng.normal(0, 1, size=K)
            
            regret_well = thompson_sampling_gaussian_known_variance(
                mu_true, h,
                prior_mean=np.zeros(K),
                prior_var=1.0,
                reward_var=1.0,
                rng=np.random.default_rng(rng.integers(0, 2**31))
            )
            results[h]['well_specified'].append(regret_well[-1])
        
            regret_mis = thompson_sampling_gaussian_known_variance(
                mu_true, h,
                prior_mean=np.zeros(K),
                prior_var=1.0 / 3.0,
                reward_var=1.0,
                rng=np.random.default_rng(rng.integers(0, 2**31))
            )


            results[h]['misspecified'].append(regret_mis[-1])
        
        well_mean = np.mean(results[h]['well_specified'])
        well_se = np.std(results[h]['well_specified']) / np.sqrt(n_sims)
        mis_mean = np.mean(results[h]['misspecified'])
        mis_se = np.std(results[h]['misspecified']) / np.sqrt(n_sims)
        print(f"  Well-specified:  Bayes Regret = {well_mean:.2f} +/- {well_se:.2f}")
        print(f"  Misspecified:    Bayes Regret = {mis_mean:.2f} +/- {mis_se:.2f}")
    
    # plt
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.array(horizons)
    
    well_means = [np.mean(results[h]['well_specified']) for h in horizons]
    well_ses = [np.std(results[h]['well_specified']) / np.sqrt(n_sims) for h in horizons]
    mis_means = [np.mean(results[h]['misspecified']) for h in horizons]
    mis_ses = [np.std(results[h]['misspecified']) / np.sqrt(n_sims) for h in horizons]
    
    ax.errorbar(x, well_means, yerr=[1.96*s for s in well_ses],
                marker='o', markersize=8, capsize=5, linewidth=2,
                label=r'TS with true prior $\mathcal{P} = \mathcal{N}(0, I)$', color='#2196F3')
    ax.errorbar(x, mis_means, yerr=[1.96*s for s in mis_ses],
                marker='s', markersize=8, capsize=5, linewidth=2,
                label=r"TS with misspecified prior $\mathcal{P}' = \mathrm{Uniform}([-1,1]^K)$", color='#F44336')
    
    ax.set_xscale('log')
    ax.set_xlabel('Time Horizon $n$')
    ax.set_ylabel('Bayesian Regret')
    ax.set_title('Part 1: Bayesian Regret of Thompson Sampling\n(Well-Specified vs Misspecified Prior)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(horizons)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    
    plt.tight_layout()
    plt.savefig("part1")
    return results


#part 2 freq regret
def run_simulation(algorithm_fn, mu_true, n, n_sims, rng, **kwargs):
    regrets = []
    for _ in range(n_sims):
        sim_rng = np.random.default_rng(rng.integers(0, 2**31))
        cum_regret = algorithm_fn(mu_true, n, rng=sim_rng, **kwargs)
        regrets.append(cum_regret[-1])
    
    regrets = np.array(regrets)
    return np.mean(regrets), np.std(regrets) / np.sqrt(n_sims)


def run_part2(seed=42, n_sims=10):
    print("\n" + "=" * 70)
    print("part 2: frequentist regret vs ts ")
    print("=" * 70)
    
    K = 10
    n = 2000
    deltas = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rng = np.random.default_rng(seed)
    
    ucb_means = []
    ucb_ses = []
    ts_means = []
    ts_ses = []
    
    for delta in deltas:
        mu_true = np.full(K, -0.5)
        mu_true[0] = 0.5 
        mu_true[1] = 0.5 - delta
        
        print(f"\nDelta = {delta:.2f} | mu = [{mu_true[0]:.2f}, {mu_true[1]:.2f}, {mu_true[2]:.2f}, ...]")
        
        # UCB
        ucb_m, ucb_s = run_simulation(
            ucb_algorithm, mu_true, n, n_sims,
            np.random.default_rng(rng.integers(0, 2**31)),
            reward_var=1.0
        )
        ucb_means.append(ucb_m)
        ucb_ses.append(ucb_s)
        
        # thompson smpling(frequentist)
        ts_m, ts_s = run_simulation(
            thompson_sampling_frequentist, mu_true, n, n_sims,
            np.random.default_rng(rng.integers(0, 2**31)),
            reward_var=1.0
        )
        ts_means.append(ts_m)
        ts_ses.append(ts_s)
        
        print(f"  UCB:  Regret = {ucb_m:.2f} +/- {ucb_s:.2f}")
        print(f"  TS:   Regret = {ts_m:.2f} +/- {ts_s:.2f}")
    

    deltas = np.array(deltas)
    ucb_means = np.array(ucb_means)
    ucb_ses = np.array(ucb_ses)
    ts_means = np.array(ts_means)
    ts_ses = np.array(ts_ses)
    
    # plt
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.errorbar(deltas, ucb_means, yerr=1.96*ucb_ses,
                marker='o', markersize=7, capsize=4, linewidth=2,
                label='UCB', color='#2196F3')
    ax.errorbar(deltas, ts_means, yerr=1.96*ts_ses,
                marker='s', markersize=7, capsize=4, linewidth=2,
                label='Thompson Sampling', color='#F44336')



#plt
    ax.set_xlabel(r'Gap Parameter $\Delta$')
    ax.set_ylabel('Expected Regret')
    ax.set_title(f'Part 2: Frequentist Regret — UCB vs Thompson Sampling\n($K={K}$, $n={n}$, {n_sims} simulations per point)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("part2")
    
    return deltas, ucb_means, ucb_ses, ts_means, ts_ses


if __name__ == "__main__":
    part1_results = run_part1(seed=42, n_sims=50)
    part2_results = run_part2(seed=42, n_sims=10)
    