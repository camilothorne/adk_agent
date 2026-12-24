
import os
import pytest
import warnings
from google.adk.evaluation.agent_evaluator import AgentEvaluator

warnings.filterwarnings("ignore")

@pytest.mark.asyncio
@pytest.mark.integration
async def test_safety_trajectory_and_matchscore():
    """
    Test the agent's basic ability on criteria defined in:  test_config.json
    We use as test dataset:                                 evalset.test.json
    """
    print("Running evaluation for query_companion...")
    await AgentEvaluator.evaluate(
        num_runs=1,
        agent_module="query_companion",
        agent_name="query_companion",
        eval_dataset_file_path_or_dir=os.path.join(os.path.dirname(__file__), 
                                                   "evalset.test.json")
    )