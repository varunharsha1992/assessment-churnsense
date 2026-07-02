"""ChurnSense — SaaS churn prediction CLI entry point."""

from src.churnsense.pipeline import run_pipeline


def main() -> None:
    run_pipeline(n_customers=5000)


if __name__ == "__main__":
    main()