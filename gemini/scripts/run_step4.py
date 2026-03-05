import importlib.util
import re
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "gemini_cli_processor.py"
spec = importlib.util.spec_from_file_location("gemini_cli_processor", MODULE_PATH)
if spec is None or spec.loader is None:
    raise ImportError(f"Failed to load gemini_cli_processor: {MODULE_PATH}")
gemini_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gemini_module)

SignConstraintProcessor = gemini_module.SignConstraintProcessor
check_gemini_rules = gemini_module.check_gemini_rules


def normalize_name(name: str) -> str:
    normalized = re.sub(r'[\\/*?:"<>|]', "", name)
    normalized = normalized.replace(" ", "_").lower().strip("_")
    return normalized


def run_step4_generate_sign_constraints(dataset_name: str) -> bool:
    check_gemini_rules()
    name = normalize_name(dataset_name)

    input_path = Path("input_json") / f"{name}_input.json"
    if not input_path.exists():
        print(f"Error: input_json file not found: {input_path}")
        print("  -> Please run Step 3 first.")
        return False

    sc_path = Path("sc_json") / f"{name}_sc.json"
    if sc_path.exists():
        print(f"Overwriting existing sign-constraint file: {sc_path}")

    processor = SignConstraintProcessor(input_dir="input_json", output_dir="sc_json")
    result = processor.process_file(input_path)
    if not result:
        print("Error: Failed to generate sign constraints.")
        return False

    sc_path.parent.mkdir(parents=True, exist_ok=True)
    sc_path.write_text(result, encoding="utf-8")
    print(f"Sign constraints saved to: {sc_path}")
    return True


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run step 4")
    parser.add_argument(
        "dataset_name",
        type=str,
        help="Dataset name (must be enclosed in double quotes)",
    )

    args = parser.parse_args()

    success = run_step4_generate_sign_constraints(dataset_name=args.dataset_name)
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
