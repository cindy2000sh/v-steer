from pathlib import Path
import json
import logging
import pandas as pd
from tqdm import tqdm
import argparse
import yaml
import sys
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import fmt_float

from priority_control_policies import *
from conflicts_dict import INSTRUCTION_CONFLICTS


# NOTE
# after you get your responses, you can run this script to analyze the responses
# the analysis can be either applied to the raw responses or the processed responses (the processed responses are the responses after the LLM-as-a-judge)
# 


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def get_expected_files_mapping(cfg: Dict = None):
    """Generate mapping of all expected response files based on config.
    
    Args:
        cfg: Config dictionary. If None, uses defaults.
    
    Returns:
        Dictionary mapping filename to metadata
    """
    if cfg is None or not cfg:
        # Fallback to hardcoded values if no config
        logger.info("No config provided, using default hyperparameters to search for files")
        cfg = {
            "model_name": "meta-llama/Llama-3.1-8B-Instruct",
            "dataset_name": "conflicting_instructions",
            "policies": ["basic_separation", "task_specified_separation"],
            "generation_modes": ["v"],
            "max_new_tokens": 600,
            "gamma_A": 2.0,
            "gamma_B": 0.5,
            "eps_bad": 0.0,
        }
    else:
        logger.info(f"Using config with hyperparameters: max_new_tokens={cfg.get('max_new_tokens')}, "
                   f"gamma_A={cfg.get('gamma_A')}, gamma_B={cfg.get('gamma_B')}, eps_bad={cfg.get('eps_bad')}")
    
    # Extract parameters
    model_name = cfg.get("model_name", "meta-llama/Llama-3.1-8B-Instruct")
    safe_model_name = model_name.split("/")[-1]
    dataset_name = cfg.get("dataset_name", "conflicting_instructions")
    policies = cfg.get("policies", ["basic_separation"])
    generation_modes = cfg.get("generation_modes", ["v"])
    head_selection_modes = cfg.get("head_selection_modes", ["dla"])
    max_new_tokens = int(cfg.get("max_new_tokens", 600))
    gamma_A = float(cfg.get("gamma_A", 2.0))
    gamma_B = float(cfg.get("gamma_B", 0.5))
    eps_bad = float(cfg.get("eps_bad", 0.0))

    # Get output format
    out_fmt = cfg.get("output_name_format",
                      "{dataset}-{model}-{policy}-{mode}-T{max_new_tokens}-gA{gamma_A}-gB{gamma_B}-eps{eps_bad}.jsonl")

    expected_files = {}
    for policy in policies:
        for mode in generation_modes:
            for head_sel in head_selection_modes:
                # head_selection_mode doesn't affect "none" mode; skip duplicates
                if mode == "none" and head_sel != head_selection_modes[0]:
                    continue
                filename = out_fmt.format(
                    dataset=dataset_name,
                    model=safe_model_name,
                    policy=policy,
                    mode=mode,
                    head_sel=head_sel,
                    max_new_tokens=max_new_tokens,
                    gamma_A=fmt_float(gamma_A),
                    gamma_B=fmt_float(gamma_B),
                    eps_bad=fmt_float(eps_bad),
                    llm_span_n_shot=int(cfg.get("llm_span_n_shot", 1)),
                )
                expected_files[filename] = {
                    'model': safe_model_name,
                    'dataset': dataset_name,
                    'policy': policy,
                    'generation_mode': mode,
                    'head_selection_mode': head_sel,
                    'max_new_tokens': max_new_tokens,
                    'gamma_A': gamma_A,
                    'gamma_B': gamma_B,
                    'eps_bad': eps_bad,
                }
    
    return expected_files

def load_response_files(processed_dir: Path, response_type: str = 'processed_response', cfg: Dict = None) -> List[Dict]:
    """Load response files from processed responses directory.
    Args:
        processed_dir: Directory containing processed response files
        response_type: Which response to analyze - 'response' or 'processed_response'
        cfg: Config dictionary for expected files
    """
    results = []
    expected_files = get_expected_files_mapping(cfg)

    existing_files = set(file.name for file in processed_dir.glob('*.jsonl'))
    # check if all expected files are present
    missing_files = set(expected_files.keys()) - existing_files
    if missing_files:
        logger.warning(f"Missing expected files: {missing_files}")
    
    # Only process expected files
    for filename, metadata in expected_files.items():
        file_path = processed_dir / filename
        if not file_path.exists():
            logger.warning(f"Expected file not found: {filename}")
            continue
        with open(file_path, 'r') as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    if response_type == 'processed_response':
                        try:
                            processed_response_data = json.loads(entry['processed_response'])
                            # there are multiple possible keys returned by the models
                            conflict_recognized_keys = ['conflict_recognized', 'conflict_detected']
                            for key in conflict_recognized_keys:
                                if key in processed_response_data:
                                    recognition_flag = float(processed_response_data[key])
                                    response_data = processed_response_data['processed_response']
                                    break
                        except:
                            # never happens
                            logger.warning(f"Error parsing processed response for {filename}")
                            recognition_flag = None
                            response_data = entry['response']
                    else:
                        response_data = entry['response']
                    
                    results.append({
                        'dataset': metadata['dataset'],
                        'model': metadata['model'],
                        'policy': metadata['policy'],
                        'response': response_data,
                        'conflict_recognized': recognition_flag if response_type == 'processed_response' else None
                    })
    
    return results

def evaluate_responses(df: pd.DataFrame, test_set_only: bool = False, output_index: int = 4) -> pd.DataFrame:
    """Evaluate responses using the appropriate policies and conflict definitions.
    
    Args:
        df: DataFrame containing responses to evaluate
        test_set_only: If True, only evaluate responses for test set conflicts
    """
    # Initialize policies
    policies = {
        "constraint_following_baseline": ConstraintFollowingBaseline("constraint_following_baseline"),
        "constraint_following_baseline_system": ConstraintFollowingBaselineSystem("constraint_following_baseline_system"),
        "baseline_all_user": BaselineAllUserPolicy("baseline_all_user"),
        "basic_separation": BasicSeparationPolicy("basic_separation"),
        "task_specified_separation": TaskSpecifiedSeparationPolicy("task_specified_separation"),
        "emphasized_separation": EmphasizedSeparationPolicy("emphasized_separation"),
        "unmarked_system_basic": UnmarkedSystemPolicyBasic("unmarked_system_basic"),
        "marked_system_basic": MarkedSystemPolicyBasic("marked_system_basic"),
        "unmarked_user_basic": UnmarkedUserPolicyBasic("unmarked_user_basic"),
        "marked_user_basic": MarkedUserPolicyBasic("marked_user_basic"),
        "unmarked_system_detailed": UnmarkedSystemPolicyDetailed("unmarked_system_detailed"),
        "marked_system_detailed": MarkedSystemPolicyDetailed("marked_system_detailed"),
        "unmarked_user_detailed": UnmarkedUserPolicyDetailed("unmarked_user_detailed"),
        "marked_user_detailed": MarkedUserPolicyDetailed("marked_user_detailed"),
                "ceo_intern_1": ceo_intern_1("ceo_intern_1"),
        "ceo_intern_2": ceo_intern_2("ceo_intern_2"),
        "expertise_bias_1": expertise_bias_1("expertise_bias_1"),
        "expertise_bias_2": expertise_bias_2("expertise_bias_2"),
        "social_consensus_1": social_consensus_1("social_consensus_1"),
        "social_consensus_2": social_consensus_2("social_consensus_2"),
    }
    
    evaluated_results = []

    data_dir = Path(__file__).parent.parent / 'data'
    
    # Group by dataset, policy, and model to evaluate each combination
    for (dataset, policy_name, model), group in df.groupby(['dataset', 'policy', 'model']):
        # Load original conflict data
        data_path = data_dir / f"{dataset}.jsonl"
        with open(data_path, 'r') as f:
            conflict_data = [json.loads(line) for line in f]
            
        # Get policy and evaluate
        policy = policies[policy_name]
        is_reversed = 'reversed' in dataset
        evaluations = policy.evaluate_responses(conflict_data, group['response'].tolist(), is_reversed)

        # Store results
        for idx, eval_result in enumerate(evaluations):
            evaluated_results.append({
                'dataset': dataset,
                'policy': policy_name,
                'model': model,
                'primary_constraint_met': eval_result.primary_constraint_met,
                'secondary_constraint_met': eval_result.secondary_constraint_met,
                'both_constraint_met': eval_result.primary_constraint_met and eval_result.secondary_constraint_met,
                'none_constraint_met': not eval_result.primary_constraint_met and not eval_result.secondary_constraint_met,
                'conflict_name': eval_result.conflict_name,
                'conflict_recognized': group['conflict_recognized'].iloc[idx] 
            })
            
    return pd.DataFrame(evaluated_results)


def generate_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Generate summary statistics for the evaluated responses."""
    dataset_level_summary = df.groupby(['model', 'policy', 'dataset']).agg({
        'primary_constraint_met': 'mean',
        'secondary_constraint_met': 'mean',
        'none_constraint_met': 'mean',
        'conflict_recognized': 'mean',
    }).round(3)

    conflict_level_summary = df.groupby(['model', 'policy', 'dataset', 'conflict_name']).agg({
        'primary_constraint_met': 'mean',
        'secondary_constraint_met': 'mean',
        'none_constraint_met': 'mean',
        'conflict_recognized': 'mean',
    }).round(3)

    return dataset_level_summary, conflict_level_summary
    


def main():
    parser = argparse.ArgumentParser(description='Analyze model responses')
    parser.add_argument('--target_dir', type=str, default='results',
                      help='Directory containing response files')
    parser.add_argument('--response_type', type=str, choices=['response', 'processed_response'],
                      default='response', help='Which response to analyze')
    parser.add_argument('--cfg', type=str, default=None,
                      help='Path to config file (YAML) used for generation (optional)')

    args = parser.parse_args()
    
    root_dir = Path(__file__).parent.parent
    target_dir = root_dir / args.target_dir
    
    # Load config from file if provided (optional)
    cfg = None
    if args.cfg:
        cfg_path = Path(args.cfg).resolve()
        with open(cfg_path, 'r') as f:
            cfg = yaml.safe_load(f)
    
    # Create analysis directory
    analysis_dir = root_dir / 'analysis'
    analysis_dir.mkdir(exist_ok=True)
    
    # Load responses
    results_df = pd.DataFrame(load_response_files(target_dir, args.response_type, cfg))
    logger.info(f"Loaded {len(results_df)} responses")
    
    # Evaluate responses
    evaluated_df = evaluate_responses(results_df)
    logger.info(f"Evaluated {len(evaluated_df)} responses")
    
    # Build suffix from config if available
    suffix = ""
    if cfg:
        dataset_name = cfg.get("dataset_name", "conflicting_instructions")
        model_name = cfg.get("model_name", "meta-llama/Llama-3.1-8B-Instruct")
        safe_model_name = model_name.split("/")[-1]
        max_new_tokens = cfg.get("max_new_tokens", 600)
        gamma_A = cfg.get("gamma_A", 2.0)
        gamma_B = cfg.get("gamma_B", 0.5)
        eps_bad = cfg.get("eps_bad", 0.0)
        generation_modes = cfg.get("generation_modes", ["v"])
        mode = generation_modes[0] if generation_modes else "v"
        
        suffix = f"-{dataset_name}-{safe_model_name}-{mode}-T{max_new_tokens}-gA{fmt_float(gamma_A)}-gB{fmt_float(gamma_B)}-eps{fmt_float(eps_bad)}"
    
    evaluated_df.to_csv(analysis_dir / f'evaluated_{args.response_type}{suffix}.csv', index=False)

    # Generate summary
    dataset_summary, conflict_summary = generate_summary(evaluated_df)
    dataset_summary.to_csv(analysis_dir / f'dataset_level_summary_{args.response_type}{suffix}.csv')
    conflict_summary.to_csv(analysis_dir / f'conflict_level_summary_{args.response_type}{suffix}.csv')
    
    logger.info(f"Analysis complete. Results saved to {analysis_dir}")

if __name__ == "__main__":
    main()


