import os
import pytest
from pathlib import Path

import dotenv

@pytest.mark.integration
def test_required_environment_variables_are_set() -> None:
    dotenv.load_dotenv(Path(__file__).with_name(".env"), override=True)
    required_variables = ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION")
    missing_variables = [
        variable for variable in required_variables
        if not os.environ.get(variable, "").strip()
    ]

    assert not missing_variables, (
        "Required environment variable(s) are missing or empty: "
        f"{', '.join(missing_variables)}. Set them in tests/.env or the "
        "process environment."
    )
