"""Train, evaluate and try a six-language detector offline."""
import argparse
from html import escape
from pathlib import Path
import time

from detector import Detector, evaluate, read_rows
from web import serve

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "train.tsv"
TEST = HERE / "test.tsv"
SAMPLES = ["Where is the nearest railway station?", "आज मुझे घर जल्दी जाना है।",
           "आज संध्याकाळी आपण कुठे जायचे?", "¿Cómo puedo llegar a la plaza?",
           "Comment se passe votre journée ?", "Wir treffen uns morgen früh."]


def render(model, params):
    text = params.get("sample", params.get("text", SAMPLES[1]))
    label = model.predict(text)
    scores = model.rank(text)
    examples = "".join(f'<button class="alt" name="sample" value="{escape(t)}">{escape(t)}</button>'
                       for t in SAMPLES)
    if label == "Unknown":
        result = "<p>Try a longer sentence in a supported language.</p>"
    else:
        rows = "".join(f'<tr><td>{escape(lang)}</td><td>{s:.3f}</td>'
                       f'<td>{scores[0][1] - s:.3f}</td></tr>' for lang, s in scores)
        result = f"""<p>Higher average log likelihood is better. These scores are not percentages.</p>
        <table><tr><th>Language</th><th>Score</th><th>Gap to first</th></tr>{rows}</table>"""
    return f"""<div class="kicker">{len(model.counts)} languages · {len(model.vocab):,} features</div>
    <h1>What language is this?</h1><p>Try a full sentence. Your text stays on this computer.</p>
    <section><form method="post"><textarea aria-label="Text to identify" name="text"
    rows="3" maxlength="3000" dir="auto">{escape(text)}</textarea>
    <p><button>Detect language</button></p></form>
    <form method="post" class="row">{examples}</form></section>
    <section><small>Best match</small><div class="big">{escape(label)}</div>{result}</section>
    <p>Names, mixed languages and unsupported languages can produce misleading matches.</p>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="demo",
                        choices=["demo", "train", "evaluate", "predict", "serve"])
    parser.add_argument("text", nargs="?", help="sentence to classify")
    parser.add_argument("--train", type=Path, default=TRAIN)
    parser.add_argument("--test", type=Path, default=TEST)
    parser.add_argument("--model", type=Path, help="write with train or read with predict / serve")
    parser.add_argument("--port", type=int, default=8054)
    args = parser.parse_args()
    try:
        if args.action in {"predict", "serve"} and args.model:
            model = Detector.load(args.model)
        else:
            start = time.perf_counter()
            training = read_rows(args.train)
            model = Detector.fit(training)
            elapsed = time.perf_counter() - start
            print(f"Trained on {len(training)} sentences in {elapsed:.4f} s "
                  f"({len(model.counts)} languages, {len(model.vocab)} features)")
        if args.action == "train":
            target = args.model or Path("detector.json")
            if target.resolve() in {args.train.resolve(), args.test.resolve()}:
                parser.error("Choose a model path separate from the dataset.")
            model.save(target)
            print("Saved", target)
        elif args.action == "serve":
            serve("Language Lens", "#743d94", lambda p: render(model, p), args.port)
        elif args.action == "predict":
            if not args.text:
                parser.error("Supply a sentence in quotes.")
            print(model.predict(args.text))
        else:
            test = read_rows(args.test)
            matrix, errors = evaluate(model, training, test)
            for label, counts in sorted(matrix.items()):
                print(f"{label:12} {counts[label]}/{sum(counts.values())}")
            print(f"Test accuracy: {len(test)-len(errors)}/{len(test)} "
                  f"({1 - len(errors)/len(test):.1%})")
            for expected, guess, sentence in errors:
                print(f"{expected} -> {guess}: {sentence}")
            if args.action == "demo":
                for text in SAMPLES:
                    print(f"{model.predict(text):12} {text}")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
