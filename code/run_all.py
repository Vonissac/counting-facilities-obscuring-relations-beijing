from __future__ import annotations

import shutil

from common import OUTPUTS
import permutation_test
import roles_and_descriptives
import spatial_models
import survey_models
import validate_results
import verify_inputs


def main() -> None:
    verify_inputs.main()
    if OUTPUTS.exists():
        shutil.rmtree(OUTPUTS)
    OUTPUTS.mkdir(parents=True)
    roles_and_descriptives.main()
    spatial_models.main()
    permutation_test.main()
    survey_models.main()
    validate_results.main()
    print("Reproduction completed successfully.")


if __name__ == "__main__":
    main()
