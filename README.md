# neurodivergent-TOM-CSE595
Codebase for CSE595 Final Project, University of Michigan F'26

This codebase is subdivided into three subdirectories, `analysis_scripts`, `dataset` and `participant_forms`.

## analysis_scripts
Here, you will find the scripts used to assess LLM understanding of user mental states. 

The same scripts and same prompts were used to analyze data from both autistic and non-autistic contributors.

We have scripts available for 6 models/model families

- OpenAI (GPT 6.2-sol)
- Anthropic (Claude Opus 5.5)
- Google Gemini (Gemini 4 Argon)
- Alibaba Qwen (Qwen3.5-9B)
- Google Gemma (gemma-4-12B-it)
- Meta Llama (Llama-3.1-8B-Instruct)

All scripts contain instructions on how they should be run.

We also provide the scripts/boards used for our overall quantitative and qualitative analyses. 

The scripts for our quantitative analysis can be found in the sub-subdirectory `quantitative_analysis`.

A link to the Miro board where our qualitative analysis was performed can be found in the sub-subdirectory `qualitative_analysis`.

## dataset
Here, you will find a dataset in both excel and csv formats, containing anonymized versions of all user contributed conversations, the model used in the conversation, user description of what they were trying to communicate, user description of the misunderstanding, user classification of this misunderstanding according to the TOMBench labels, and whether the user is autistic (boolean value).

There are three files here, `combined_dataset`, `allistic_dataset`, and `autistic_dataset`. All have the fields listed above, though only the combined dataset has the autistic label, because in the separated datasets, this information would be redundant. 

Additionally, since both autistic and allistic data contributors used respondent IDs increasing from 1, in the combined dataset, these are revised to A\# for autistic contributors and B\# for allistic (baseline) contributors. Both datasets have gaps in respondent IDs (e.g. jumping from 1 to 3 in the autistic dataset and from 3 to 5 in the allistic dataset). This is a result of individuals agreeing to contribute and being assigned a responder ID, but not ultimately contributing data. 

## participant_forms
Here, you will find the consent forms and data collection forms provided to both autistic and non-autistic data contributors.

Consent forms are different between the autistic and non-autistic users due to different eligibility criteria, but offer the same protections around anonymity

Collection forms are the same for both groups, but are uploaded separately because they were two separate forms for ease of data processing.

