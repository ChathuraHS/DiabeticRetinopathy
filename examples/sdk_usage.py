"""Minimal example of using the Diabetic Retinopathy SDK.

Educational use only - the output is not a medical diagnosis.

    pip install -e ./sdk[inference]
    python examples/sdk_usage.py --model models/efficientnet_b0/best_model.pth --image retina.png
"""

import argparse

from diabetic_retinopathy import DRClient, DRError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to best_model.pth from src/train.py")
    parser.add_argument("--image", required=True, help="Path to a .jpg/.jpeg/.png retinal image")
    parser.add_argument("--overlay", default="gradcam_overlay.png", help="Where to save the Grad-CAM overlay")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    try:
        with DRClient(model_path=args.model, device=args.device) as client:
            info = client.get_model_info()
            print(f"Model: {info.architecture} ({info.model_id}) on {info.device}")

            result = client.predict(args.image)
            print(f"Predicted grade: {result.grade} ({result.grade_name}), score {result.score:.2f}")
            if result.probabilities:
                for name, probability in result.probabilities.items():
                    print(f"  {name:<14} {probability:.1%}")
                print(f"Approximate confidence: {result.confidence:.1%}")
            else:
                print("No calibration found: probabilities unavailable.")

            explanation = client.explain(args.image)
            print("Saved overlay:", explanation.save_overlay(args.overlay))
            print(result.disclaimer)
    except DRError as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()
