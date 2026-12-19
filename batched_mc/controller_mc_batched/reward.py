"""Success-gated token-saving utility; incorrect outcomes receive zero."""
from rl_controller.contracts import reward_components as baseline_components

REWARD_VERSION = 'success-only-remaining-v1'

def reward_components(grade, outcome, state, remaining_budget_weight):
    result = baseline_components(grade, outcome, state, remaining_budget_weight)
    if not grade.success:
        result['remaining_bonus'] = 0.0
    result['total'] = result['accuracy'] + result['remaining_bonus']
    result['remaining_bonus_requires_success'] = True
    result['reward_version'] = REWARD_VERSION
    return result
