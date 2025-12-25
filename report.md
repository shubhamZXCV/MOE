# Link to hugging face
[hugging face](https://huggingface.co/shubhamZXCV/moe)

# Model Evaluation Results

## Quantitative Performance Comparison

| Model Name | Samples | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | BERTScore F1 | Compression Ratio | Extractiveness |
|------------|---------|----------|----------|----------|------|--------------|------------------|----------------|
| BART | 11334 | 0.455 ± 0.165 | 0.224 ± 0.171 | 0.372 ± 0.172 | 0.146 ± 0.138 | 0.757 ± 0.081 | 0.088 ± 0.102 | 65.35 ± 20.60 |
| Llama3.2-1B | 11334 | 0.244 ± 0.099 | 0.073 ± 0.070 | 0.177 ± 0.079 | 0.036 ± 0.035 | 0.615 ± 0.067 | 0.240 ± 0.304 | 71.71 ± 17.48 |
| T5-Base | 11334 | 0.310 ± 0.128 | 0.096 ± 0.101 | 0.240 ± 0.117 | 0.061 ± 0.060 | 0.679 ± 0.067 | 0.080 ± 0.078 | 80.87 ± 16.08 |
| MoE-Hash-NoLB-MHA | 11334 | 0.227 ± 0.108 | 0.051 ± 0.075 | 0.183 ± 0.096 | 0.032 ± 0.031 | 0.611 ± 0.059 | 0.092 ± 0.111 | 33.17 ± 20.89 |
| MoE-Hash-WithLB-MHA | 11334 | 0.227 ± 0.108 | 0.051 ± 0.075 | 0.183 ± 0.096 | 0.032 ± 0.031 | 0.611 ± 0.059 | 0.092 ± 0.111 | 33.17 ± 20.89 |
| MoE-TopK-NoLB-MHA | 11334 | 0.229 ± 0.112 | 0.052 ± 0.080 | 0.182 ± 0.100 | 0.031 ± 0.030 | 0.618 ± 0.061 | 0.091 ± 0.119 | 32.82 ± 21.21 |
| MoE-TopK-WithLB-GQA | 11334 | 0.213 ± 0.110 | 0.046 ± 0.075 | 0.172 ± 0.099 | 0.040 ± 0.049 | 0.618 ± 0.069 | 0.094 ± 0.110 | 29.44 ± 20.40 |
| MoE-TopK-WithLB-MHA | 11334 | 0.217 ± 0.108 | 0.047 ± 0.075 | 0.173 ± 0.095 | 0.040 ± 0.046 | 0.626 ± 0.062 | 0.093 ± 0.128 | 29.30 ± 20.38 |
|LORA|11334|0.335|0.110|0.262|0.071|0.69|0.08|72.45|
## Qualitative Analysis

## BART Model Qualitative Analysis

### BART Model Sample Analysis

---

#### Sample 1: Firearms Case in Edinburgh
**Original Text Focus:** Police searched properties and seized **three firearms, ammunition, and a five-figure sum of money**. A 26-year-old man was **arrested and charged** in Edinburgh.

* **Prediction Summary:** "A man has been charged in connection with the seizure of **firearms and ammunition** in **Edinburgh**."
* **Reference Summary:** "A man has appeared in court after firearms, ammunition and cash were seized by police in Edinburgh."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | **Highly Relevant.** It captures the core event (man charged) and the central items seized (**firearms and ammunition**) and the **location (Edinburgh)**. It only omits the cash, which is a minor detail. | **5/5** |
| **Coherence** | The sentence is well-constructed, clear, and flows perfectly. | **5/5** |
| **Fluency** | The summary is grammatically correct and uses natural journalistic language. | **5/5** |
| **Facts** | **Factually Consistent.** The key facts—a man charged, seizure of firearms/ammunition, and the location—are all faithful to the input document. | **5/5** |

---

#### Sample 2: West Brom Appointment
**Original Text Focus:** West Brom appoints **Nicky Hammond** (a **48-year-old former Arsenal goalkeeper**) who had a long association with **Reading** (where he was previously director of football).

* **Prediction Summary:** "West Bromwich Albion have appointed **Steve Evans** as their new **director of football** following his departure from **Reading**."
* **Reference Summary:** "West Brom have appointed Nicky Hammond as technical director, ending his 20-year association with Reading."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | **Highly Relevant.** It captures the major points: **West Brom appointment**, the **job role** (Director of Football/Technical Director), and the connection to the club he left (**Reading**). It misses the appointee's correct name. | **4/5** |
| **Coherence** | The sentence is clear, logically structured, and flows well. | **5/5** |
| **Fluency** | The summary is grammatically perfect and fluent. | **5/5** |
| **Facts** | **Factually Inconsistent.** The model **hallucinates the name** of the new director, substituting **Steve Evans** for **Nicky Hammond**. It correctly identifies the clubs and the general context of the role. | **2/5** |

---

#### Sample 3: Leicester Tigers Injury
**Original Text Focus:** Leicester Tigers player **Miles Benjamin** is likely out for the **rest of the season** with a **knee injury** (expected recovery in 8-10 weeks), confirmed by Director of Rugby **Richard Cockerill**.

* **Prediction Summary:** "**Leicester Tigers** scrum-half **Jamie Benjamin** will miss the rest of the season with a **knee injury**."
* **Reference Summary:** "Leicester Tigers winger **Miles Benjamin** is likely to be out for the rest of the season because of a **knee injury**, reports BBC Radio Leicester."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | **Highly Relevant.** It captures the core points: **Leicester Tigers** player out for the **rest of the season** due to a **knee injury**. It excludes the Director's quote but retains the main outcome. | **5/5** |
| **Coherence** | The sentence is direct, well-constructed, and flows smoothly. | **5/5** |
| **Fluency** | The summary is grammatically correct and reads naturally. | **5/5** |
| **Facts** | **Minor Inconsistencies.** The model gets the **first name wrong** (**Jamie** instead of **Miles**) and the **position wrong** (**scrum-half** instead of Winger, though the original document does mention a scrum-half named Sam Harrison nearby). The core facts of the injury, club, and duration are correct. | **3/5** |

---

### BART Model Strengths and Weaknesses

#### Strengths:
1. **High Content Relevance:** BART consistently captures the main thrust and critical details of the source document, achieving high scores in this dimension.
2. **Excellent Coherence and Fluency:** The model produces exceptionally well-written, grammatically correct, and natural-sounding summaries, suitable for journalistic purposes.
3. **Strong Context Retention:** It reliably retains crucial contextual information like clubs, general job roles, injuries, and locations.

#### Weaknesses:
1. **Entity Hallucination:** Similar to other models, BART is prone to **hallucinating proper nouns**, specifically **first names** (e.g., Steve Evans for Nicky Hammond, Jamie Benjamin for Miles Benjamin), while retaining the family name or job title. This impacts factual accuracy.
2. **Role Ambiguity/Mismapping:** In Sample 3, the model likely confused the injured player's details with those of another player mentioned in the original document (Sam Harrison, a scrum-half), leading to an incorrect position.

#### Recommendations for Improvement:
1. **Refined Entity Preservation:** Implement a stronger focus during the decoding process to ensure accurate preservation of proper nouns, especially in summary tasks where small details are critical.
2. **Clearer Subject/Object Distinction:** Improve the model's ability to clearly distinguish between multiple entities mentioned in the source document to prevent attribute swapping (e.g., mixing up the name/role of two different people).

## Llama3.2-1B Model Qualitative Analysis

### Llama3.2-1B Model Sample Analysis

---

#### Sample 1: Firearms Case in Edinburgh 🛡️
**Original Text Focus:** A **26-year-old man** was arrested and charged after **firearms, ammunition, and a five-figure sum of money** were seized in **Edinburgh**. He appeared in court on **Thursday**.

* **Prediction Summary:** "Police have arrested a **26-year-old man** in connection with a **firearms investigation** in **Edinburgh**. He has been charged with **possession of firearms, ammunition and a large sum of cash**. He is due to appear at Edinburgh Sheriff Court on **Friday**."
* **Reference Summary:** "A man has appeared in court after firearms, ammunition and cash were seized by police in Edinburgh."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | **Highly Relevant.** It captures all critical facts: the man's age, location, arrest, charges, and items seized (firearms, ammunition, cash). It is comprehensive. | **5/5** |
| **Coherence** | The summary is a well-structured narrative, logically moving from the arrest to the charges and the court appearance. | **5/5** |
| **Fluency** | Excellent grammar and natural, professional language flow. | **5/5** |
| **Facts** | **Minor Inconsistency.** It correctly states he was charged and appeared, but changes the court date from **Thursday** (Original) to **Friday** (Prediction). All other details (age, items, location) are correct. | **4/5** |

---

#### Sample 2: West Brom Appointment ⚽
**Original Text Focus:** West Brom appointed **Nicky Hammond** as technical director. He is a **48-year-old former Arsenal goalkeeper** and was previously **director of football at Reading** for 20 years.

* **Prediction Summary:** "West Bromwich Albion have announced the appointment of **former England goalkeeper Nicky Foran** as **director of football**. **Foran**, who played for the club between 2000 and 2004, will be in charge of the club's first team and youth academy. He will also be in charge of the club's academy"
* **Reference Summary:** "West Brom have appointed Nicky Hammond as technical director, ending his 20-year association with Reading."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | **Partial Relevance.** It correctly identifies the club (WBA) and the event (appointment for a management role). It misses the Reading association and fabricates a playing history at WBA. It includes multiple incorrect details. | **2/5** |
| **Coherence** | The sentence structure is logical, but the internal repetition of the job description ("will be in charge of the club's first team and youth academy. **He will also be in charge of the club's academy**") makes the flow redundant. | **3/5** |
| **Fluency** | Generally good grammar, but the redundant phrasing at the end impacts fluency and conciseness. | **4/5** |
| **Facts** | **Major Inconsistency/Hallucination.** The model gets the **first name wrong** (**Nicky Foran** vs. Nicky Hammond), fabricates him being a **"former England goalkeeper"** (Original says "former Arsenal goalkeeper"), and **fabricates a playing history at WBA** (Original says he played at Reading). The fact that he was appointed is correct, but the surrounding details are highly inaccurate. | **1/5** |

---

#### Sample 3: Torquay United Eunan O'Kane money 💸
**Original Text Focus:** Torquay United boss **Kevin Nicholson** says money from **Eunan O'Kane's** transfer clause will go to the **cash-strapped club**, not the playing squad. Nicholson mentions the money is not for him.

* **Prediction Summary:** "Former Plymouth Argyle and Republic of Ireland midfielder **Chris Nicholson** says he will not be getting any money from the sale of his former club. "**I don't think I'll be getting anything**," he told BBC Devon. "**There's more important things**." The Gulls are still looking for new owners having been taken over by"
* **Reference Summary:** "Torquay United boss Kevin Nicholson says none of the money from Eunan O'Kane's move to Leeds from Bournemouth will go to the playing squad."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | **Partial Relevance.** It captures the general theme of a football person named **Nicholson** not getting money, and uses his correct quote. However, it completely misses the source of the money (**Eunan O'Kane's sell-on clause**) and **fabricates Nicholson's first name, former club, and position** (Chris, Plymouth Argyle, Midfielder vs. Kevin, Torquay Boss). | **3/5** |
| **Coherence** | The flow is awkward due to the abrupt ending and the quotation integration. The fabricated details disrupt the semantic focus. | **3/5** |
| **Fluency** | The quotes are accurate, but the sentence structure is poor, leading to a fragmented end where the sentence is cut off mid-thought ("...having been taken over by"). | **3/5** |
| **Facts** | **Major Inconsistency/Attribute Swapping.** The model gets the **first name wrong** (**Chris** vs. Kevin) and incorrectly attributes him as a former **Plymouth Argyle midfielder** instead of the Torquay United boss. The money is also incorrectly implied to be from the sale of his *former club*, not a transfer clause. | **1/5** |

---

### Llama3.2-1B Model Strengths and Weaknesses

#### Strengths:
1. **High Fluency and Grammatical Structure:** The model generally produces very readable and grammatically sound summaries.
2. **Accurate Fact Extraction (Sample 1):** When the source is short and focused, the model can achieve near-perfect factual fidelity, capturing most specific numbers and entities.
3. **Quote Integration:** It successfully extracts and integrates direct quotes from the source text (Sample 3).

#### Weaknesses:
1. **Plausible Hallucination and Attribute Swapping:** The model frequently fabricates specific, plausible-sounding details (**names, dates, former club associations**) that are incorrect. It often swaps the correct name for an incorrect one (e.g., Nicky Foran for Nicky Hammond; Chris Nicholson for Kevin Nicholson).
2. **Redundancy and Fragmentation:** The output can sometimes be unnecessarily repetitive (Sample 2) or end abruptly (Sample 3), suggesting occasional issues with the termination/conciseness mechanism.
3. **Poor Retention of Unique Context:** It struggles to retain the unique context that defines the story (e.g., the Eunan O'Kane sell-on clause in Sample 3).

#### Recommendations for Improvement:
1. **Improve Named Entity Factual Guardrails:** Focus on preventing the model from generating plausible but incorrect names, dates, and affiliations, as this is the most common source of error.
2. **Refine Redundancy Control:** Adjust decoding parameters to prevent token repetition and ensure a clean, non-repetitive final summary.
3. **Enhance Abstraction of Causal Detail:** Ensure the summary captures *why* the main event is happening (e.g., the transfer clause) and not just *who* is saying *what*.

## T5-base Model Qualitative Analysis

### T5-base Model Sample Analysis

---

#### Sample 1: Firearms Case in Edinburgh
**Original Text Focus:** Police seized firearms, ammunition, and cash after searching properties; a 26-year-old man was arrested and charged, appearing in court.

* **Prediction Summary:** "A man has been charged with burglary in Edinburgh."
* **Reference Summary:** "A man has appeared in court after firearms, ammunition and cash were seized by police in Edinburgh."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | The summary captures the central event (man charged in Edinburgh) but replaces the crucial facts (**firearms, ammunition, cash seizure**) with a less severe, incorrect crime (**burglary**). It excludes the main point of the police operation. | **2/5** |
| **Coherence** | The single sentence is grammatically and semantically sound. It flows perfectly as a statement. | **5/5** |
| **Fluency** | The summary is grammatically correct and fluent. | **5/5** |
| **Facts** | **Factually Inconsistent.** The T5-base model hallucinates the charge as "**burglary**" when the original text strongly implies a charge related to the seized items (firearms/cash), and the source only says he was "arrested and charged," not specifying the crime. | **1/5** |

---

#### Sample 2: West Brom Appointment
**Original Text Focus:** West Brom appoints **Nicky Hammond** as technical director, ending his 20-year association with **Reading**, where he was previously director of football and youth academy director.

* **Prediction Summary:** "West Brom have confirmed the appointment of a new director of football to their academy."
* **Reference Summary:** "West Brom have appointed Nicky Hammond as technical director, ending his 20-year association with Reading."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | The summary is partially relevant: it correctly identifies a **new appointment** at **West Brom** in a football management role. However, it mistakenly places the role specifically in the **academy** and completely misses the key context of the person's **20-year history with Reading** and their name. | **3/5** |
| **Coherence** | The sentence is clear, concise, and flows smoothly. | **5/5** |
| **Fluency** | The summary is grammatically perfect and reads naturally. | **5/5** |
| **Facts** | **Factually Inconsistent.** The model gets the **role wrong** (Director of Football for the academy vs. Technical Director for the club) and misses the **name**, making it low-fidelity to the source. | **2/5** |

---

#### Sample 3: Torquay United Eunan O'Kane money
**Original Text Focus:** Torquay United will not give any money from **Eunan O'Kane's** move (due to a **15% sell-on clause** from 2012) to the playing squad; the manager says it will go to the **cash-strapped club** instead.

* **Prediction Summary:** "O'Kane O'Kane will not be getting any money from the Gulls, says manager John Nicholson."
* **Reference Summary:** "Torquay United boss Kevin Nicholson says none of the money from Eunan O'Kane's move to Leeds from Bournemouth will go to the playing squad."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | The summary captures the core point that **no money is going to the squad** (the prediction says O'Kane won't get money, which is implied if the squad won't). However, it uses a highly repetitive and awkward phrase (**"O'Kane O'Kane"**), and gets the manager's **first name wrong** (John vs. Kevin). | **3/5** |
| **Coherence** | Despite the awkward repetition, the single sentence expresses a complete, unified idea without semantic tangents. | **4/5** |
| **Fluency** | The repetition of "O'Kane O'Kane" is a significant grammatical and stylistic error, severely impacting fluency. The rest of the sentence is fine. | **2/5** |
| **Facts** | **Factually Inconsistent.** It incorrectly names the manager as **John Nicholson** (instead of Kevin Nicholson) and uses the bizarre repetition. The core fact about the money distribution is loosely captured but poorly expressed. | **2/5** |

---

### T5-base Model Strengths and Weaknesses

#### Strengths:
1. **High Fluency and Coherence:** The model consistently produces grammatically correct and highly fluent English sentences with strong semantic flow (scores of 5/5 in almost all Coherence and Fluency metrics).
2. **Conciseness:** T5 is highly effective at abstracting and condensing the original text into a single, short summary sentence.

#### Weaknesses:
1. **Poor Factual Fidelity (Hallucination):** The model is highly prone to **factual errors** where it substitutes correct details for incorrect, yet plausible-sounding, information (e.g., "burglary" for firearm seizure, "John Nicholson" for Kevin Nicholson).
2. **Missing Key Context:** It often retains generic actions while discarding the **most important details** that differentiate the story (e.g., the specific seized items in Sample 1, the name/history in Sample 2).
3. **Detail Degradation:** Specific names and roles are often generalized or incorrectly swapped, suggesting T5 struggles with high-fidelity retention of proper nouns and specific job titles when summarizing.

#### Recommendations for Improvement:
1. **Enhance Factual Constraints:** For models used in summarization, explicit training or a generation constraint should penalize the hallucination of facts, especially the modification of proper nouns and critical context.
2. **Prioritize Proper Nouns/Entities:** The model needs to be more reliable in extracting and preserving key named entities (people, places, specific items) from the source document.
3. **Mitigate Repetition (Sample 3):** Address the occasional strange token repetition errors ("O'Kane O'Kane"), which severely impact fluency and readability.

## MoE-TopK-WithLB-MHA Model Qualitative Analysis

### MoE-TopK-WithLB-MHA Model Sample Analysis

---

#### Sample 1: Firearms Case in Edinburgh
**Original Text Focus:** Police searched properties and seized **firearms, ammunition, and cash**. A 26-year-old man was **arrested and charged**, appearing at Edinburgh Sheriff Court.

* **Prediction Summary:** "A man has been arrested on suspicion of **arson** after a woman was found dead at a house in **Glasgow**."
* **Reference Summary:** "A man has appeared in court after firearms, ammunition and cash were seized by police in Edinburgh."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | It retains only the generic structure: "A man has been arrested...". **Crucial details** (firearms, cash, Edinburgh) are entirely replaced with completely fabricated, sensational details (arson, death, Glasgow). It excludes all main points. | **1/5** |
| **Coherence** | The sentence itself is well-formed, fluent, and coherent, despite being entirely irrelevant to the source text. | **5/5** |
| **Fluency** | The summary is grammatically perfect and reads naturally. | **5/5** |
| **Facts** | **Completely False/Hallucinated.** It gets the **crime wrong** (arson vs. firearms/cash seizure), the **outcome wrong** (a woman found dead vs. man in court), and the **location wrong** (Glasgow vs. Edinburgh). The prediction is a plausible news headline but is unfaithful to the input. | **0/5** |

---

#### Sample 2: West Brom Appointment
**Original Text Focus:** West Brom appoints **Nicky Hammond** as technical director, ending his 20-year association with **Reading**.

* **Prediction Summary:** "Former England captain and former England captain and former England captain **John Terry** has **died** at the age of **83**."
* **Reference Summary:** "West Brom have appointed Nicky Hammond as technical director, ending his 20-year association with Reading."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | **Zero relevance.** It completely ignores the story about the West Brom appointment and the person mentioned (Nicky Hammond). It fabricates a story about a famous, but unrelated, football figure (**John Terry**). | **0/5** |
| **Coherence** | The repetition of "**former England captain and former England captain**" makes the sentence highly repetitive and structurally poor, despite conveying a single, albeit false, idea. | **2/5** |
| **Fluency** | The extreme repetition of the phrase is a major fluency failure. The use of "died" and "83" is grammatically correct, but the repetition dominates. | **1/5** |
| **Facts** | **Completely False/Hallucinated.** Every single detail is incorrect. **John Terry is alive**, he is **not 83**, and he is **not the subject** of the original document. This is a severe failure of factual accuracy. | **0/5** |

---

#### Sample 3: Torquay United Eunan O'Kane money
**Original Text Focus:** Torquay United boss **Kevin Nicholson** says money from **Eunan O'Kane's** transfer clause will go to the **cash-strapped club**, not the playing squad.

* **Prediction Summary:** "League One side **Walsall** have signed former Rangers and Hibernian striker **Ryan Giggs** on a two-year deal."
* **Reference Summary:** "Torquay United boss Kevin Nicholson says none of the money from Eunan O'Kane's move to Leeds from Bournemouth will go to the playing squad."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | **Zero relevance.** It replaces the story about **Torquay's finances and an ex-player's transfer clause** with a completely different football transfer story (Walsall signing Ryan Giggs). It excludes all main points of the source text. | **0/5** |
| **Coherence** | The sentence is clear, well-structured, and flows perfectly as a standalone transfer announcement. | **5/5** |
| **Fluency** | The summary is grammatically correct and fluent. | **5/5** |
| **Facts** | **Completely False/Hallucinated.** **Ryan Giggs** is a Welsh legend, **not** a former Rangers/Hibernian striker, and is **not** the subject of the original text. The transfer details are entirely fabricated. | **0/5** |

---

### MoE-TopK-WithLB-MHA Model Strengths and Weaknesses

#### Strengths:
1. **High Fluency and Grammatical Structure:** When not crippled by repetition (Sample 2), the model produces sentences that are grammatically correct and semantically cohesive. It can structure a sentence well.

#### Weaknesses:
1. **Catastrophic Factual Hallucination:** This is the model's most severe weakness. In all three samples, the model produces summaries that are completely unfaithful to the source text, replacing almost every critical detail (names, locations, crimes, outcomes) with entirely fabricated information, often about unrelated, highly famous subjects (John Terry, Ryan Giggs).
2. **Zero Content Relevance:** The summaries are news headlines plausible in a general context but bear no relation to the input document's main points.
3. **Repetition Failure (Coherence/Fluency):** In Sample 2, the severe, debilitating repetition ("former England captain and former England captain...") indicates a significant failure in the generation/decoding process for some inputs.

#### Recommendations for Improvement:
1. **Implement Severe Fact-Checking Guards:** The model's training or decoding strategy must be fundamentally revised to prevent the wholesale replacement of facts with high-profile, unrelated names and events.
2. **Improve Source Material Adherence:** The mechanism connecting the output summary to the input document's actual content is broken. The model must be penalized for losing all core entities and context.
3. **Address Repetition Artifacts:** Investigate the cause of the extreme token repetition to ensure fluent, non-redundant output.

## LORA Experts Model Qualitative Analysis

### LORA Experts Model Sample Analysis

---

#### Sample 1: Firearms Case in Edinburgh 🛡️
**Original Text Focus (Documents):** Police seized **three firearms, ammunition, and cash** in **Edinburgh**. A **26-year-old man** was arrested and charged.

* **Prediction Summary (predictions):** "Police have arrested a man in **Edinburgh** on suspicion of **supplying firearms and ammunition** to a man who was allegedly armed with a gun."
* **Reference Summary (references):** "A man has appeared in court after firearms, ammunition and cash were seized by police in Edinburgh."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | **Relevant.** It correctly identifies the **location (Edinburgh)** and the **crime (firearms/ammunition)**. However, it changes the action from a *seizure/arrest* to a more complex, inferred crime of *supplying*, and **hallucinates a second armed man**. | **3/5** |
| **Coherence** | The sentence is grammatically clear and flows well, presenting a coherent, albeit incorrect, narrative. | **5/5** |
| **Fluency** | The summary is grammatically correct and reads fluently and naturally. | **5/5** |
| **Facts** | **Factually Inconsistent (Inferential Error).** The model fabricates key details: the specific charge (**supplying**) and the involvement of **another armed man**. The original only mentions one man being arrested and charged for the items seized. | **2/5** |

---

#### Sample 2: West Brom Appointment ⚽
**Original Text Focus (Documents):** West Brom appointed a new director who is a **48-year-old former Arsenal goalkeeper** and was previously **director of football at Reading** for 20 years. (Reference identifies him as **Nicky Hammond**.)

* **Prediction Summary (predictions):** "West Brom have appointed **former Manchester United goalkeeper David Ayrs** as their new **director of football**."
* **Reference Summary (references):** "West Brom have appointed Nicky Hammond as technical director, ending his 20-year association with Reading."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | **Partial Relevance.** It correctly identifies the club (**West Brom**) and the event (**appointed a new director of football**). However, it misses the crucial link to Reading and replaces all personal details with **fabricated ones** (David Ayrs, former Man Utd goalkeeper). | **2/5** |
| **Coherence** | The sentence is clear, well-structured, and flows perfectly. | **5/5** |
| **Fluency** | The summary is grammatically correct and fluent. | **5/5** |
| **Facts** | **Major Inconsistency/Hallucination.** The model gets the **name wrong** (David Ayrs vs. Nicky Hammond), the **previous club affiliation wrong** (Man Utd vs. Arsenal/Reading), and misses the 20-year Reading association entirely. | **1/5** |

---

#### Sample 3: Hospital Appointment Letters 🏥
**Original Text Focus (Documents):** East Sussex NHS Trust apologized because an **external printing company miscoded approximately 850 letters** sent in March, resulting in a leaflet suggesting patients might have **cancer** being included in the wrong appointment letters.

* **Prediction Summary (predictions):** "A hospital trust has apologised after **a patient's information leaflets were mistakenly inserted with a hospital appointment letter**."
* **Reference Summary (references):** "Hospital bosses in Sussex have apologised after **about 850 patients were sent leaflets in error suggesting they might have cancer**."

| Dimension | Observation | Score (1-5) |
| :--- | :--- | :--- |
| **Content Relevance** | **Partial Relevance.** It captures the general theme (hospital apology for mistaken leaflet) but **misses the two most critical details**: the **scale of the error (850 patients)** and the **severity of the content (suggesting cancer)**. It makes the incident sound generic. | **3/5** |
| **Coherence** | The sentence is grammatically sound, clear, and flows logically. | **5/5** |
| **Fluency** | The summary is grammatically correct and fluent. | **5/5** |
| **Facts** | **Factually Vague.** The facts presented are correct ("mistakenly inserted"), but by omitting the numbers and the cancer scare, the summary is not faithful to the *significance* of the facts in the original document. | **3/5** |

---

### LORA Experts Model Strengths and Weaknesses

#### Strengths:
1. **Excellent Fluency and Coherence:** The model consistently produces perfectly fluent, grammatically correct, and logically coherent sentences across all samples (5/5).
2. **Generic Context Retention:** It reliably identifies and preserves the high-level context (e.g., a man arrested in Edinburgh, a football appointment at West Brom, a hospital apology).

#### Weaknesses:
1. **Aggressive Hallucination and Inferential Errors:** The model frequently invents specific, key facts, often replacing correct names/affiliations with incorrect ones (David Ayrs, Man Utd) or building an elaborate, unverified narrative (supplying firearms and a second armed man).
2. **Missing Critical Detail:** In Sample 3, the model failed to retain the most critical numerical (**850 patients**) and contextual (**suggesting cancer**) information, significantly reducing the summary's informational value.
3. **Plausibility Over Fidelity:** The hallucinations are often plausible news headlines, indicating the model prioritizes generating a fluent, well-formed sentence over being factually bound to the source text.

#### Recommendations for Improvement:
1. **Stricter Factual Guardrails:** The model needs to be heavily regularized against replacing named entities (people, teams) or key quantifiable facts (numbers, specific charges).
2. **Improve Salience Detection:** Enhance the ability to identify and include the most salient and severe details (like the cancer scare or the quantity of people affected) to ensure the summary is highly informative.

## Key Observations

1. **BART** shows the best performance across most metrics:
   - Highest ROUGE scores (ROUGE-1: 0.455, ROUGE-2: 0.224, ROUGE-L: 0.372)
   - Highest BLEU score (0.146)
   - Highest BERTScore F1 (0.757)
   - Most efficient compression ratio (0.088)

2. **T5-Base** shows moderate performance but has:
   - Second-best ROUGE scores
   - Highest extractiveness score (80.87%)

3. **Llama3.2-1B** shows:
   - Moderate performance across metrics
   - Notably higher compression ratio (0.240)
   - High extractiveness (71.71%)

4. **MoE Variants**:
   - Similar performance across different configurations
   - Lower extractiveness scores (29-33%)
   - Comparable compression ratios (around 0.09)
   - TopK variants show slightly better BERTScore F1 compared to Hash variants

Note: All metrics are reported as mean ± standard deviation. The number of samples varies between models (11334 for BART, Llama, and T5; 1000 for MoE variants).

# Visualisations

### Hash with load balancer
![](/MoE/visualizations/hash_withLB_mha_decoder_layer_0.png)
### Hash without load balancer
![](/MoE/visualizations/hash_noLB_mha_decoder_layer_0.png)
### Top K with load balancer
![](/MoE/visualizations/topk_withLB_mha_decoder_layer_0.png)
### Top K without load balancer
![](/MoE/visualizations/topk_noLB_mha_decoder_layer_0.png)
### Top K with load balancer (GQA)
![](/MoE/visualizations/topk_withLB_gqa_decoder_layer_0.png)

# Hyperparameters details
> Check readme.md 
> everything is defined in the source code nicely and seperately

# Compute Details
* RTX 4090 
* 24GB VRAM with AMD EPYC series processor
* 20GB hard disk


