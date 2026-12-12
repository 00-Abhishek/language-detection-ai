# Language Lens · Train a language detector in 20 minutes

Train a character-based classifier entirely offline with Python 3.10+ and the standard library. The included data covers English, Hindi, Marathi, Spanish, French and German. Hindi and Marathi share Devanagari, so recognizing the script alone cannot solve this exercise.

## A 20-minute experiment

| Minutes | Try this |
|---|---|
| 0–3 | Run `python main.py` and inspect the six example predictions. |
| 3–6 | Run `python main.py train` to save a model to detector.json. |
| 6–10 | Run `python main.py serve --model detector.json` and open [the lab](http://127.0.0.1:8054). |
| 10–15 | Compare full sentences, names and mixed-language messages. Stop the server with Ctrl+C. |
| 15–20 | Add fresh training examples to a copy of train.tsv, retrain and evaluate on untouched examples. |

```powershell
python main.py predict "आज मुझे स्कूल जाना है।" --model detector.json
python main.py predict "Wie geht es dir heute?"
python main.py evaluate
python -m unittest -v
```

Without a model path, prediction and the browser demo fit the included training set at startup. Evaluation always fits the specified training data again.

## Model

Unicode normalization and case folding preserve accented characters and combining marks. The model counts single characters and word-boundary-aware sequences of two, three and four characters. A multinomial Naive Bayes classifier compares languages with equal prior probabilities and additive smoothing of 0.2. The interface shows average log likelihood over known features. A small difference between the top two scores suggests ambiguity.

## Results and limits

The original example corpus contains **180 training sentences and 60 separate test sentences**, with 30 and 10 per language. The topics are parallel across languages. On Python 3.14, one run read the training file and fit 7,769 features in 0.014 seconds, excluding interpreter startup and saving. All 60 test sentences were classified correctly.

These small, authored examples share a writing style. The result cannot establish accuracy on real chats, dialects or new domains. The model returns Unknown for fewer than three letters, little alphabet overlap, missing longer features or a tie. It cannot reliably recognize unsupported languages in a familiar script. For example, it labeled the Italian sentence “Ciao come stai oggi?” as English. It assigns only one label to mixed-language text.

## Use your own data

Create two UTF-8 files without headers. Each line contains a language name, one tab and a sentence. Include every language in both files. Duplicate normalized sentences and overlap between training and test files are rejected. Keep the test file separate while improving the training corpus.

```powershell
python main.py train --train my_train.tsv --model my.local.json
python main.py evaluate --train my_train.tsv --test my_test.tsv
python main.py serve --model my.local.json
```
