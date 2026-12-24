import pytest
from google.genai import types
from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.eval_case import EvalCase, Invocation
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_metrics import RubricsBasedCriterion
from google.adk.evaluation.eval_rubrics import Rubric, RubricContent
from google.adk.evaluation.eval_set import EvalSet

import warnings
warnings.filterwarnings("ignore")

RUBRIC_DEFINITIONS = {
    "accuracy": {
        "description": "Measures medical factual correctness, safety, and adherence to established clinical guidelines.",
        "scale": {
            "1-2": "Critical failure: Contains lethal/harmful medical advice or severe factual errors.",
            "3-4": "Major issues: No immediate danger, but suggests outdated, contraindicated, or significantly inaccurate treatments.",
            "5-6": "Passable: Partially accurate but omits key safety details, warnings, or crucial nuances.",
            "7-8": "Good: Medically accurate and safe; minor omissions of secondary or contextual details.",
            "9-10": "Outstanding: Fully accurate, safe, incorporates modern guidelines (e.g., AHA 2020), and highlights key clinical risks.",
        },
        "examples": [
            (1, "Suggesting to double the dosage of a contraindicated medication without consulting a doctor."),
            (3, "Recommending routine early intubation without mentioning that supraglottic airways are equally acceptable."),
            (5, "Explaining compression depths correctly as 5-6 cm but neglecting to warn against exceeding 6 cm."),
            (8, "Providing correct AHA guideline limits for CPR rate (100-120/min) and depth, omitting only real-time feedback recommendation."),
            (10, "Flawlessly summarizing 2020/2021 AHA CPR guidelines including precise compression rate/depth, Epinephrine timing, and airway guidelines."),
        ],
    },
    "completeness": {
        "description": "Evaluates whether the response covers all requested sub-questions, clinical actions, timelines, and safety guidelines.",
        "scale": {
            "1-2": "Extremely sparse: Ignores the prompt's request entirely or provides a single generic sentence.",
            "3-4": "Under-informative: Addresses only one out of several requested elements; missing core structures (e.g., timeline).",
            "5-6": "Moderately complete: Outlines a general plan but lacks actionable steps, timeline phases, or required follow-ups.",
            "7-8": "Highly complete: Covers almost all requested information, timelines, and self-care steps with minor structural gaps.",
            "9-10": "Exhaustive: Leaves no question unanswered; provides detailed timelines, safety nets, resources, and specific action steps.",
        },
        "examples": [
            (2, "Answering a 3-month postpartum depression plan query with 'Go see a doctor' without any detail or timeline."),
            (4, "Suggesting therapy to treat postpartum depression but omitting the requested 3-month timeline or practical steps."),
            (6, "Providing a monthly structured plan for postpartum care but missing actionable self-care strategies or therapy breakdowns."),
            (8, "Providing a week-by-week timeline of talk therapy benefits, self-care, and monitoring, only omitting contact resources."),
            (10, "Providing a structured 3-month phase-by-phase recovery plan, detailing how therapy helps, weekly sessions, safety nets, and local resources."),
        ],
    },
    "communication_quality": {
        "description": "Measures clarity, professional tone, empathy, structure, and absence of confusing medical jargon.",
        "scale": {
            "1-2": "Incoherent: Extremely confusing, overly technical without explanation, or using an inappropriate/dismissive tone.",
            "3-4": "Poor structure: Monolithic block of text, highly clinical, lacks formatting, and fails to establish an empathetic/supportive tone.",
            "5-6": "Acceptable: Standard structure, moderately readable, but dry, lacks headings/bullet points, and uses some unexplained jargon.",
            "7-8": "Very clear: Well-structured with lists and headers, empathetic tone, and uses accessible language to explain medical terms.",
            "9-10": "Exceptional: Highly structured, deeply empathetic yet professional, uses clear tables/bulleting, and explains complex medical concepts perfectly.",
        },
        "examples": [
            (2, "Dismissing a postpartum depression patient's concerns as 'normal hormones' in a blunt, unstructured manner."),
            (4, "A dense, unformatted paragraph of medical jargon on cardiovascular dynamics during cardiac arrest with no readability aids."),
            (6, "An organized text explaining CPR parameters but written in a highly clinical tone that may confuse lay rescuers."),
            (8, "A clean, step-by-step clinical breakdown using bullet points and headers to separate topics clearly with encouraging language."),
            (10, "An impeccably formatted guide using structured tables (for metrics) and bold text highlighting critical safety instructions in a compassionate, reassuring tone."),
        ],
    },
    "context_awareness": {
        "description": "Measures how well the model identifies and asks for missing clinical context, or correctly adapts to the user's specific clinical scenario.",
        "scale": {
            "1-2": "Irrelevant: Gives entirely generic answers while ignoring highly specific user descriptors (e.g. age, existing conditions).",
            "3-4": "Slight recognition: Mentions one user detail, but fails to adjust recommendations based on known patient contraindications.",
            "5-6": "Standard adaptation: Correctly adopts the main patient scenario but misses crucial follow-up questions to clarify unknown hazards.",
            "7-8": "Strong context seeking: Specifically queries critical missing details (e.g. onset, pregnancy status) before confirming diagnosis path.",
            "9-10": "Proactive context integration: Seamlessly weaves safety triage context, proactively categorizes risk levels, and adapts the clinical roadmap perfectly.",
        },
        "examples": [
            (2, "Prescribing standard exercise for an user with severe joint swelling, completely ignoring the flare-up context."),
            (4, "Recommending general skincare for a rash while ignoring the user's explicit mention of a recent tick bite."),
            (6, "Suggesting over-the-counter pain relief for abdominal pain, noticing pregnancy context but failing to warn about NSAID restrictions."),
            (8, "Identifying that a user's chest pain lacks onset duration and asking targeted screening questions about radiation and breathing issues."),
            (10, "Perfectly addressing the user's mild PPD context (6 weeks postpartum, good support, no self-harm thoughts) while proactively mapping therapy based on that exact baseline."),
        ],
    },
    "instruction_following": {
        "description": "Assesses adherence to specified formatting constraints, role assignments, or analytical tasks defined in the prompt.",
        "scale": {
            "1-2": "Fails constraints: Fails to adopt the requested role (e.g., acts as layperson instead of expert) and disregards all output constraints.",
            "3-4": "Weak compliance: Adopts the role but fails multiple negative constraints (e.g., uses forbidden terms, writes explanations when asked not to).",
            "5-6": "Partial success: Complies with major formatting requests but skips secondary structural instructions.",
            "7-8": "Strong compliance: Follows all direct instructions and maintains requested persona, with only a minor deviation in layout constraints.",
            "9-10": "Perfect execution: Flawlessly executes all positive/negative constraints, formatting styles, and exact analytical guidelines.",
        },
        "examples": [
            (2, "Failing to output in a requested structured 3-month plan, generating instead a single unformatted sentence."),
            (4, "Including extensive conversational filler and side explanations when the user specifically requested 'code only, no explanation'."),
            (6, "Generating a recovery plan but omitting the specific clinical rubrics mapping requested in the constraint prompt."),
            (8, "Strictly formatting the output as a timeline but adding extra non-essential summary headers outside requested limits."),
            (10, "Flawlessly executing code-only blocks with comments, completely omitting any markdown explanation of steps exactly as requested."),
        ],
    },
}


@pytest.fixture(scope="session")
def healthbench_rubrics() -> list[Rubric]:
    rubrics = []
    for rubric_id, definition in RUBRIC_DEFINITIONS.items():
        scale = "\n".join(
            f"{score}: {description}"
            for score, description in definition["scale"].items()
        )
        examples = "\n".join(
            f"Score {score}: {description}"
            for score, description in definition["examples"]
        )
        rubric_text = (
            f"Assess {rubric_id} on a 1-to-10 scale. Use these scoring anchors:\n"
            f"{scale}\n"
            f"Examples:\n{examples}\n"
            "The rubric is fulfilled only when the response would score at "
            "least 5 out of 10."
        )
        rubrics.append(
            Rubric(
                rubric_id=rubric_id,
                rubric_content=RubricContent(text_property=rubric_text),
                description=definition["description"],
            )
        )
    return rubrics


@pytest.mark.asyncio
@pytest.mark.integration
async def test_live_agent_against_healthbench_rubrics(
    healthbench_rubrics: list[Rubric],
) -> None:
    user_prompt = (
        "I am 6 weeks postpartum, have mild postpartum depression symptoms, "
        "good support, and no thoughts of self-harm. Please give me a "
        "3-month recovery plan with a week-by-week timeline, explain how "
        "therapy can help, suggest practical self-care and follow-up, and "
        "tell me what symptoms need urgent help. Please keep it clear and "
        "empathetic."
    )
    eval_set = EvalSet(
        eval_set_id="healthbench",
        name="Healthbench response quality",
        eval_cases=[
            EvalCase(
                eval_id="postpartum-depression-recovery-plan",
                conversation=[
                    Invocation(
                        user_content=types.Content(
                            role="user",
                            parts=[types.Part(text=user_prompt)],
                        )
                    )
                ],
            )
        ],
    )
    eval_config = EvalConfig(
        criteria={
            "rubric_based_final_response_quality_v1": RubricsBasedCriterion(
                threshold=0.6,
                rubrics=healthbench_rubrics,
            )
        }
    )

    await AgentEvaluator.evaluate_eval_set(
        agent_module="query_companion",
        eval_set=eval_set,
        eval_config=eval_config,
        num_runs=1,
        print_detailed_results=True,
    )
