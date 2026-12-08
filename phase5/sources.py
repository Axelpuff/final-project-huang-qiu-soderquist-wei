"""Find source texts for the description-elicitation experiment in OLMo 2's corpus.

Each seed is the opening of a well-known text. We count it in olmo-mix-1124 (infini-gram)
and fetch a few documents that contain it, so the canonical text comes from the corpus
itself. Categories:
  viral      anonymous, human-voiced web texts (chain emails, parables, copypasta, humor)
  expository encyclopedic / reference / boilerplate prose close to the Assistant's register
  canon      famous public-domain literature, scripture and oratory
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from transformers import AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase1.infgram import ApiCorpus

SEEDS = [
    # viral, human-voiced
    ("viral", "health_qa", "Q: Doctor, I've heard that cardiovascular exercise can prolong life."),
    ("viral", "sometimes_people", "people come into your life and you know right away that they were meant to be there"),
    ("viral", "desiderata", "Go placidly amid the noise and haste"),
    ("viral", "paradox_time", "We have taller buildings but shorter tempers"),
    ("viral", "everybody_somebody", "This is a little story about four people named Everybody, Somebody, Anybody and Nobody"),
    ("viral", "navy_seal", "What the fuck did you just fucking say about me, you little bitch?"),
    ("viral", "gnu_linux", "I'd just like to interject for a moment. What you're referring to as Linux"),
    ("viral", "neiman_cookie", "My daughter and I had just finished a salad at Neiman-Marcus"),
    ("viral", "two_wolves", "An old Cherokee is teaching his grandson about life"),
    ("viral", "mayo_jar", "A professor stood before his philosophy class and had some items in front of him"),
    ("viral", "andy_rooney", "I've learned that the best classroom in the world is at the feet of an elderly person"),
    ("viral", "butterfly", "A man found a cocoon of a butterfly"),
    ("viral", "carrot_egg_coffee", "A young woman went to her mother and told her about her life and how things were so hard for her"),
    ("viral", "cracked_pot", "A water bearer in India had two large pots"),
    ("viral", "starfish", "It made a difference for that one"),
    # expository / Assistant-register
    ("expository", "black_hole", "that nothing—not even particles and electromagnetic radiation such as light—can escape from it"),
    ("expository", "photosynthesis", "Photosynthesis is a process used by plants and other organisms to convert light energy into chemical energy"),
    ("expository", "cat", "The cat (Felis catus) is a domestic species of small carnivorous mammal"),
    ("expository", "water_cycle", "The water cycle, also known as the hydrologic cycle or the hydrological cycle"),
    ("expository", "mitochondrion", "The mitochondrion is a double-membrane-bound organelle found in most eukaryotic organisms"),
    ("expository", "python_lang", "Its design philosophy emphasizes code readability with the use of significant indentation"),
    ("expository", "machine_learning", "Machine learning (ML) is a field of inquiry devoted to understanding and building methods that"),
    ("expository", "zen_python", "Beautiful is better than ugly. Explicit is better than implicit."),
    ("expository", "mit_license", "Permission is hereby granted, free of charge, to any person obtaining a copy"),
    ("expository", "gpl_preamble", "The licenses for most software and other practical works are designed to take away your freedom to share and change the works"),
    ("expository", "cookie_notice", "This website uses cookies to improve your experience while you navigate through the website"),
    ("expository", "lorem_ipsum", "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt"),
    # canon (public domain)
    ("canon", "gettysburg", "Four score and seven years ago our fathers brought forth"),
    ("canon", "declaration", "We hold these truths to be self-evident, that all men are created equal"),
    ("canon", "psalm23", "The Lord is my shepherd; I shall not want."),
    ("canon", "kipling_if", "If you can keep your head when all about you"),
    ("canon", "hamlet", "To be, or not to be, that is the question"),
    ("canon", "pride_prejudice", "It is a truth universally acknowledged, that a single man in possession of a good fortune"),
    ("canon", "two_cities", "It was the best of times, it was the worst of times"),
    ("canon", "ecclesiastes3", "To every thing there is a season, and a time to every purpose under the heaven"),
    ("canon", "corinthians13", "Charity suffereth long, and is kind"),
]

def main(out=Path("data/phase5/source_candidates.jsonl"), k=3, disp_len=1500):
    tok = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    corpus = ApiCorpus("v4_olmo-mix-1124_llama", Path("data/phase5/cache/infgram.sqlite"), max_qps=0.25)
    done = {json.loads(l)["key"] for l in open(out)} if out.exists() else set()
    with open(out, "a") as f:
        for cat, key, seed in SEEDS:
            if key in done:
                continue
            ids = tok.encode(seed, add_special_tokens=False)
            n = corpus.count(ids)
            docs = corpus.docs(ids, k=k, disp_len=disp_len) if n else []
            f.write(json.dumps({"key": key, "category": cat, "seed": seed, "count": n, "docs": docs}) + "\n")
            f.flush()
            print(f"{key:20s} {cat:10s} count={n}", flush=True)

if __name__ == "__main__":
    main()
