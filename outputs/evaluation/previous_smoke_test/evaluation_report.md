# QuizGen AI - Phase 2 Model Evaluation Report

## 1. Quantitative Benchmark Metrics
Evaluated on **15 held-out SciQ test samples**.

| Metric | Score | Interpretation |
|---|---|---|
| **BLEU (SacreBLEU)** | **19.18** | Geometric mean of n-gram precision with brevity penalty |
| **ROUGE-1** | **35.07%** | Unigram lexical recall and precision overlap |
| **ROUGE-2** | **23.52%** | Bigram phrase structure preservation |
| **ROUGE-L** | **32.26%** | Longest Common Subsequence (sentence order fidelity) |
| **Exact Match (EM)** | **0.0%** | Identical character/word match with reference |

## 2. Linguistic & Structural Diagnostics
| Diagnostic | Percentage |
|---|---|
| **Grammatical Validity** (Interrogative prefix & '?' suffix) | **0.0%** |
| **Context Relevance** (>=30% token overlap with passage) | **86.67%** |

## 3. Critical Analysis: Limitations of BLEU & ROUGE for Question Generation
> [!NOTE] Viva Defense & Technical Rationale:
> 1. **Paraphrase Penalization**: Natural language offers multiple valid ways to ask the same inquiry (e.g., *"What is the function of mitochondria?"* vs *"Which organelle produces cellular energy?"*). BLEU and ROUGE penalize legitimate semantic paraphrases because they strictly reward verbatim surface n-gram matches.
> 2. **Reference Ambiguity**: SciQ questions were authored by crowdsourced human contributors who chose arbitrary phrasings. A model generating a grammatically flawless, factually precise question can still register low BLEU if its phrasing diverges from the singular reference author.
> 3. **Answerability Over Overlap**: The ultimate measure of question generation quality is whether the question is **answerable from the context** and **targets the intended answer**, which n-gram metrics cannot evaluate.

## 4. Sample Model Predictions
| **Context** | Oxidants and Reductants Compounds that are capable of accepting electrons, such as O 2 or F2, are ca... |
| **Answer** | `oxidants` |
| **Reference** | Compounds that are capable of accepting electrons, such as o 2 or f2, are called what? |
| **Generated** | **Oxidants and Reductants Compounds that are capable of accepting electrons, such as O 2 or F2, are calledoxidants (or reducing agents) because they can oxidize other compounds** |
| **EM Match** | False |
|---|---|

| **Context** | But transgenic animals just have one novel gene. What about an animal with a whole new genome? Could... |
| **Answer** | `clone` |
| **Reference** | What term in biotechnology means a genetically exact copy of an organism? |
| **Generated** | **human cloning is one of the inevitable outcomes of modern biotechnology.** |
| **EM Match** | False |
|---|---|

| **Context** | Figure 29.7 Vertebrata are characterized by the presence of a backbone, such as the one that runs th... |
| **Answer** | `backbone` |
| **Reference** | Vertebrata are characterized by the presence of what? |
| **Generated** | **Figure 29.7 Vertebrata** |
| **EM Match** | False |
|---|---|

| **Context** | As you know, the surface of Earth is not flat. Some places are high, and some places are low. For ex... |
| **Answer** | `elevation` |
| **Reference** | What is the height above or below sea level called? |
| **Generated** | **An accurate location must take into account the third dimension** |
| **EM Match** | False |
|---|---|

| **Context** | Tree rings, ice cores, and varves indicate the environmental conditions at the time they were made.... |
| **Answer** | `tree rings` |
| **Reference** | Ice cores, varves and what else indicate the environmental conditions at the time of their creation? |
| **Generated** | **True** |
| **EM Match** | False |
|---|---|

| **Context** | Plant hormones are chemical signals that control different processes in plants.... |
| **Answer** | `plant hormones` |
| **Reference** | What chemical signals in plants control different processes? |
| **Generated** | **Plant hormones are chemical signals that control different processes in plants** |
| **EM Match** | False |
|---|---|

| **Context** | Gametogenesis (Spermatogenesis and Oogenesis) Gametogenesis, the production of sperm and eggs, invol... |
| **Answer** | `sperm and eggs` |
| **Reference** | Meiosis is part of the process of gametogenesis, which is the production of what? |
| **Generated** | **Gametogenesis** |
| **EM Match** | False |
|---|---|

| **Context** | Figure 44.18 Deciduous trees are the dominant plant in the temperate forest. (credit: Oliver Herold)... |
| **Answer** | `deciduous` |
| **Reference** | Which type of tree is dominant in temperate forests? |
| **Generated** | **Figure 44.18** |
| **EM Match** | False |
|---|---|

| **Context** | There is also a correlation between viscosity and molecular shape. Liquids consisting of long, flexi... |
| **Answer** | `highly viscous` |
| **Reference** | What kind of viscosity is found in long-chain hydrocarbons? |
| **Generated** | **Liquids consisting of long, flexible molecules tend to have higher viscosities than those composed of shorter-chain molecules** |
| **EM Match** | False |
|---|---|

| **Context** | Ionic compounds have strong electrostatic attractions between oppositely charged ions in a regular a... |
| **Answer** | `regular array` |
| **Reference** | Ionic compounds have strong electrostatic attractions between oppositely charged ions in this? |
| **Generated** | **ionic compounds have strong electrostatic attractions between oppositely charged ions in a regular array.** |
| **EM Match** | False |
|---|---|

