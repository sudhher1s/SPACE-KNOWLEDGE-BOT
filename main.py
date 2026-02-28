"""
Layer 10 — User Interface (CLI)
Interactive command-line interface for the AI Launch Integration Advisor.
"""

import logging
import sys

from rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

BANNER = r"""
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║     🚀  AI Launch Integration Advisor                           ║
║         for Small Satellite Missions                             ║
║                                                                  ║
║     Powered by NASA Documentation + Gemini 2.5 Flash             ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""

ORBIT_OPTIONS = [
    "LEO (Low Earth Orbit)",
    "LEO (Sun-Synchronous)",
    "MEO (Medium Earth Orbit)",
    "GEO (Geostationary)",
    "GTO (Geostationary Transfer Orbit)",
    "Polar Orbit",
    "Other",
]

DEPLOYMENT_OPTIONS = [
    "CubeSat Deployer (P-POD, NRCSD)",
    "ESPA Ring Adapter",
    "Free-Flyer Separation",
    "Hosted Payload",
    "Cluster Deployment",
    "Other",
]

RISK_OPTIONS = [
    "Low — mission-critical, zero tolerance for failure",
    "Medium — some flexibility, prefer proven methods",
    "High — accepts experimental approaches for cost savings",
]


def get_user_input(prompt: str, options: list[str] = None) -> str:
    """
    Get user input, optionally from a list of numbered options.

    Args:
        prompt: The input prompt to display.
        options: Optional list of choices.

    Returns:
        The user's input string.
    """
    print(f"\n{prompt}")

    if options:
        for i, opt in enumerate(options, 1):
            print(f"  {i}. {opt}")
        print()

        while True:
            choice = input("  ➤ Enter number or type custom value: ").strip()
            if not choice:
                print("  ⚠  Please enter a value.")
                continue

            try:
                idx = int(choice)
                if 1 <= idx <= len(options):
                    return options[idx - 1]
                else:
                    print(f"  ⚠  Please enter a number between 1 and {len(options)}.")
            except ValueError:
                return choice  # Accept custom text input
    else:
        while True:
            value = input("  ➤ ").strip()
            if value:
                return value
            print("  ⚠  Please enter a value.")


def collect_mission_parameters() -> dict:
    """Interactively collect all mission parameters from the user."""

    print("\n" + "─" * 60)
    print("  📋  MISSION PARAMETERS INPUT")
    print("─" * 60)

    params = {}

    params["payload_mass"] = get_user_input(
        "1️⃣  Payload Mass (e.g., '50 kg', '6U CubeSat ~12 kg'):"
    )

    params["orbit_type"] = get_user_input(
        "2️⃣  Orbit Type:",
        options=ORBIT_OPTIONS,
    )

    params["power_requirement"] = get_user_input(
        "3️⃣  Power Requirement (e.g., '28V, 100W', '50W peak'):"
    )

    params["deployment_type"] = get_user_input(
        "4️⃣  Deployment Type:",
        options=DEPLOYMENT_OPTIONS,
    )

    params["launch_timeline"] = get_user_input(
        "5️⃣  Launch Timeline (e.g., 'Q3 2025', 'Within 12 months'):"
    )

    params["risk_tolerance"] = get_user_input(
        "6️⃣  Risk Tolerance:",
        options=RISK_OPTIONS,
    )

    return params


def display_recommendation(recommendation: str) -> None:
    """Display the formatted recommendation."""
    print("\n" + "═" * 60)
    print("  🛰️  LAUNCH INTEGRATION RECOMMENDATION")
    print("═" * 60)
    print()
    print(recommendation)
    print()
    print("═" * 60)
    print("  ℹ️  This recommendation is based on NASA Launch Services")
    print("      documentation and should be reviewed by qualified")
    print("      mission integration engineers before action.")
    print("═" * 60)


def main():
    """Main CLI entry point."""
    print(BANNER)

    # Initialize RAG pipeline
    try:
        print("  ⏳ Initializing AI advisor...")
        pipeline = RAGPipeline(top_k=5)
        print("  ✅ AI advisor ready!\n")
    except ValueError as e:
        print(f"\n  ❌ Configuration Error: {e}")
        print("     Please ensure GEMINI_API_KEY is set in your .env file.")
        sys.exit(1)
    except Exception as e:
        print(f"\n  ❌ Initialization Error: {e}")
        sys.exit(1)

    while True:
        try:
            # Collect mission parameters
            mission_params = collect_mission_parameters()

            # Confirm parameters
            print("\n" + "─" * 60)
            print("  📡  MISSION SUMMARY")
            print("─" * 60)
            for key, value in mission_params.items():
                label = key.replace("_", " ").title()
                print(f"    • {label}: {value}")

            confirm = input("\n  ➤ Proceed with analysis? (Y/n): ").strip().lower()
            if confirm == "n":
                print("  ↩  Restarting parameter input...\n")
                continue

            # Run RAG pipeline
            print("\n  ⏳ Analyzing mission parameters against NASA documentation...")
            print("     This may take a moment...\n")

            recommendation = pipeline.run(mission_params)
            display_recommendation(recommendation)

            # Ask to continue
            again = input("\n  ➤ Analyze another mission? (Y/n): ").strip().lower()
            if again == "n":
                print("\n  👋 Thank you for using AI Launch Integration Advisor!")
                print("     Safe launches! 🚀\n")
                break

        except KeyboardInterrupt:
            print("\n\n  👋 Session ended. Safe launches! 🚀\n")
            break
        except Exception as e:
            logger.error(f"Error during analysis: {e}")
            print(f"\n  ❌ Error: {e}")
            print("     Please try again.\n")


if __name__ == "__main__":
    main()
