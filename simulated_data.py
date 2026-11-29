import numpy as np

from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import accuracy_score, confusion_matrix
from itertools import permutations
from pathlib import Path

from save_results import save_all_results


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

FIGURES_DIR = Path("figures")
RESULTS_DIR = Path("results")
# True hidden states in the simulated market:
# 0 = Bull market, 1 = Bear market, 2 = Sideways market.
STATE_NAMES = {0: "Bull", 1: "Bear", 2: "Sideways"}
NUM_STATES = len(STATE_NAMES)


# Transition matrix for Bull, Bear, and Sideways states.
TRANSITION_MATRIX = np.array([
    [0.95, 0.02, 0.03],
    [0.04, 0.92, 0.04],
    [0.03, 0.03, 0.94],
])

# Initial state probabilities.
INITIAL_PROBS = np.array([1 / 3, 1 / 3, 1 / 3])

# Number of observations.
N_OBSERVATIONS = 2000
N_INITIALIZATIONS = 10
OBSERVATION_SCALE = 100.0

# Gaussian emission parameters.
EMISSION_MEANS = np.array([0.005, -0.005, 0.0])
EMISSION_STD_DEVS = np.array([0.005, 0.01, 0.002])


# Simulate the hidden state sequence.
true_states = np.empty(N_OBSERVATIONS, dtype=int)
true_states[0] = np.random.choice(NUM_STATES, p=INITIAL_PROBS)

for t in range(1, N_OBSERVATIONS):
    true_states[t] = np.random.choice(
        NUM_STATES,
        p=TRANSITION_MATRIX[true_states[t - 1]],
    )


# Simulate one return for each hidden state.
simulated_returns = np.random.normal(
    loc=EMISSION_MEANS[true_states],
    scale=EMISSION_STD_DEVS[true_states],
)


# Fit several HMMs and keep the fit with the highest log-likelihood. Scaling
# returns improves numerical conditioning without changing their separation.
observations = (simulated_returns * OBSERVATION_SCALE).reshape(-1, 1)
best_model = None
best_log_likelihood = -np.inf

for seed in range(N_INITIALIZATIONS):
    candidate_model = GaussianHMM(
        n_components=NUM_STATES,
        covariance_type="diag",
        n_iter=500,
        # A small improvement in log-likelihood is not meaningful here because
        # the data contain 2,000 simulated observations. This also prevents
        # numerical round-off near a local optimum from producing warnings.
        tol=0.1,
        random_state=seed,
    )
    candidate_model.fit(observations)
    log_likelihood = candidate_model.score(observations)

    if log_likelihood > best_log_likelihood:
        best_log_likelihood = log_likelihood
        best_model = candidate_model

model = best_model


# Print diagnostics for the parameters learned by Baum-Welch.
print("Estimated means (scaled return units):")
print(best_model.means_)
print("Estimated variances (scaled return units):")
print(best_model.covars_)
print("Estimated transition matrix:")
print(best_model.transmat_)
print("Converged:")
print(best_model.monitor_.converged)


# Predict the hidden states with the fitted model.
predicted_states = model.predict(observations)
print("Predicted state counts:")
print(np.unique(predicted_states, return_counts=True))


# Diagnostic: run Viterbi with the known parameters used to generate the data.
ground_truth_model = GaussianHMM(
    n_components=NUM_STATES,
    covariance_type="diag",
    init_params="",
    params="",
)
ground_truth_model.startprob_ = INITIAL_PROBS
ground_truth_model.transmat_ = TRANSITION_MATRIX
ground_truth_model.means_ = (EMISSION_MEANS * OBSERVATION_SCALE).reshape(-1, 1)
ground_truth_model.covars_ = (EMISSION_STD_DEVS ** 2 * OBSERVATION_SCALE ** 2).reshape(-1, 1)
ground_truth_predicted_states = ground_truth_model.predict(observations)
ground_truth_accuracy = accuracy_score(true_states, ground_truth_predicted_states)
print("Ground-truth-parameter Viterbi accuracy:")
print(ground_truth_accuracy)


# HMM state labels are arbitrary, so align them before comparing states.
best_mapping = None
best_accuracy = -1.0

for permutation in permutations(range(NUM_STATES)):
    mapping = np.array(permutation)
    mapped_states = mapping[predicted_states]
    current_accuracy = accuracy_score(true_states, mapped_states)

    if current_accuracy > best_accuracy:
        best_accuracy = current_accuracy
        best_mapping = mapping

aligned_predicted_states = best_mapping[predicted_states]
state_order = np.argsort(best_mapping)


# Evaluate the state predictions.
classification_accuracy = accuracy_score(
    true_states,
    aligned_predicted_states,
)
state_confusion_matrix = confusion_matrix(
    true_states,
    aligned_predicted_states,
    labels=range(NUM_STATES),
)


# Align estimated parameters with the true state labels.
estimated_means = model.means_.ravel()[state_order] / OBSERVATION_SCALE
estimated_variances = (
    model.covars_.ravel()[state_order] / OBSERVATION_SCALE ** 2
)
estimated_transition_matrix = model.transmat_[state_order][:, state_order]
estimated_initial_probs = model.startprob_[state_order]


save_all_results(
    true_states=true_states,
    predicted_states=aligned_predicted_states,
    simulated_returns=simulated_returns,
    classification_accuracy=classification_accuracy,
    best_log_likelihood=best_log_likelihood,
    state_confusion_matrix=state_confusion_matrix,
    true_transition_matrix=TRANSITION_MATRIX,
    estimated_transition_matrix=estimated_transition_matrix,
    estimated_means=estimated_means,
    estimated_variances=estimated_variances,
    state_names=STATE_NAMES,
    true_means=EMISSION_MEANS,
    true_variances=EMISSION_STD_DEVS ** 2,
    results_dir=RESULTS_DIR,
    figures_dir=FIGURES_DIR,
)
