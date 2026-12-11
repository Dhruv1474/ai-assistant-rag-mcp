from transformers import pipeline, logging

logging.set_verbosity_error()
logging.disable_progress_bar()

ner = pipeline("ner",model="dslim/bert-base-NER",aggregation_strategy="first")

text = "My name is Dhruv Sharma, I work at zorvex Technologies in Chennai."

def mask_entities(text):
    results = ner(text)

    for r in results:
        print(r["word"],r["entity_group"],r["start"],r["end"])


    LABELS = {"PER":"[NAME]","LOC":"[LOCATION]"}

    masked = text
    for r in reversed(results):
        if r["entity_group"] in LABELS:
            masked = masked[:r["start"]] + LABELS[r["entity_group"]] + masked[r["end"]:]

    return masked

print(mask_entities("My name is Dhruv Sharma, I work at zorvex Technologies in Chennai."))
print(mask_entities("Hi, I am Priya from Mumbai. How many sick leaves do I get?"))