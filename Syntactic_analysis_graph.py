import spacy
from spacy import displacy

nlp = spacy.load("en_core_web_sm")

def visualize_dependency_tree(text):

    doc = nlp(text)

    print("依存关系标记说明:")
    print(spacy.explain("nsubj"), "|", spacy.explain("dobj"), "|", spacy.explain("prep"), "|", spacy.explain("pobj"))
    print("-" * 50)

    print(f"句子: '{text}'")
    print("{:<10} | {:<10} | {:<15} | {:<10}".format("Token", "Dep", "Head", "Children"))
    print("-" * 50)
    for token in doc:
        children = [child.text for child in token.children]
        print("{:<10} | {:<10} | {:<15} | {:<10}".format(
            token.text, token.dep_, token.head.text, ", ".join(children)))

    html = displacy.render(doc, style="dep", jupyter=False, options={'distance': 90})

    with open("dependency_tree.html", "w", encoding="utf-8") as f:
        f.write(html)

    print("\n可视化已保存到 dependency_tree.html")


if __name__ == "__main__":
    sentence = "The quick brown fox jumps over the lazy dog"
    visualize_dependency_tree(sentence)