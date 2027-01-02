# Golden data: attribution

Human-written requests from the open sources below. Every request was kept as written or truncated, with personal data (e-mail addresses, phone numbers, credentials, personal names) replaced by placeholders; the flows were added by in-house generators and rules (or built by a person). No outside model wrote or rewrote any request or flow. One line per training, eval and paraphrase-bank row, with the link to the item (the linked page names its author), is in attribution.jsonl; review-queue rows carry their link and license in review_queue/requests.csv.

Share-alike (CC BY-SA) training rows are only in train_sa.jsonl; eval rows and paraphrase_bank.json phrases (under sources) that are share-alike are flagged license_sa, so all can be dropped by file or flag. Any dataset released from them must be licensed CC BY-SA 4.0.

## API-Bank, test-data only

- Source: https://huggingface.co/datasets/liminghao1630/API-Bank
- License: MIT
- Version: 12e8158b7628c168f07e8f31fbbe3445e99f44cf
- Copyright: The API-Bank authors (Alibaba DAMO Academy)
- Rows: review_queue/requests.csv: 86
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows. Eval only: never used for training.

## BIRD Mini-Dev, 2025 archive, SQLite only

- Source: https://huggingface.co/datasets/birdsql/bird_mini_dev
- License: CC-BY-SA-4.0 (share-alike)
- Version: 5b256b5a9c17478f06ed6912612e9a14d17065c8
- Copyright: The BIRD team (HKU and Alibaba DAMO)
- Rows: eval_candidates/golden_eval_format.jsonl: 3, eval_candidates/golden_eval_glue.jsonl: 50, eval_candidates/golden_eval_reserve.jsonl: 429, review_queue/requests.csv: 18
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows. Eval only: never used for training.

## CoNaLa curated

- Source: https://huggingface.co/datasets/neulab/conala
- License: MIT (intents are Stack Overflow titles, CC BY-SA) (share-alike)
- Version: fbc749f1c537e5c3834e93b15784302e331debe2
- Copyright: CMU NeuLab and Stack Overflow authors
- Rows: paraphrase_bank.json: 29, review_queue/requests.csv: 315
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows.

## Super User (HuggingFaceTB stackexchange_2025_md mirror)

- Source: https://huggingface.co/datasets/HuggingFaceTB/stackexchange_2025_md
- License: CC BY-SA (per post ContentLicense) (share-alike)
- Version: fe382c48856f4eae5d8402cd4aa9be55ee1e1ee0
- Copyright: Stack Exchange, Inc. and the post authors
- Rows: paraphrase_bank.json: 37, review_queue/requests.csv: 315
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows.

## Azure Logic Apps templates (AI and RAG templates dropped)

- Source: https://github.com/Azure/LogicAppsTemplates
- License: MIT
- Version: e6b7d87e120a400b3e321caacf858c08fa4d060f
- Copyright: Microsoft Corporation
- Rows: review_queue/requests.csv: 24
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows.

## MASSIVE en-US (email_* and calendar_* intents)

- Source: https://github.com/alexa/massive
- License: CC-BY-4.0
- Version: 940fd47a81eaa7f2cc7b129674d945d618ac38c2
- Copyright: Amazon.com, Inc. or its affiliates
- Rows: paraphrase_bank.json: 61, review_queue/requests.csv: 315
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows.

## Microsoft Learn, Azure Logic Apps articles (no ai-usage tag)

- Source: https://github.com/MicrosoftDocs/azure-docs
- License: CC-BY-4.0
- Version: b14ab79c38d6a923abce3222f3c8a24aa89fd70d
- Copyright: Microsoft Corporation
- Rows: paraphrase_bank.json: 1, review_queue/requests.csv: 87
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows.

## Node-RED cookbook

- Source: https://github.com/node-red/cookbook.nodered.org
- License: Apache-2.0
- Version: fb7093115e01b16a52b84af4acd043c49162d672
- Copyright: OpenJS Foundation and Node-RED contributors
- Rows: review_queue/requests.csv: 49
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows.

## ODEX English

- Source: https://huggingface.co/datasets/neulab/odex
- License: CC-BY-SA-4.0 (share-alike)
- Version: c3741a66c486b1a23beefdf6c75b06dba288d4f9
- Copyright: CMU NeuLab and Stack Overflow authors
- Rows: paraphrase_bank.json: 1, review_queue/requests.csv: 86
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows.

## OSWorld

- Source: https://github.com/xlang-ai/OSWorld
- License: Apache-2.0
- Version: ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42
- Copyright: XLANG Lab, The University of Hong Kong
- Rows: review_queue/requests.csv: 174
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows. Eval only: never used for training.

## PnP Power Automate samples

- Source: https://github.com/pnp/powerautomate-samples
- License: MIT
- Version: e5cd64c1e12aa38cf0a8b397b8ef791c572d1f94
- Copyright: Microsoft 365 Community (PnP) and the named sample authors
- Rows: review_queue/requests.csv: 16
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows.

## Spider (question field only)

- Source: https://huggingface.co/datasets/xlangai/spider
- License: CC-BY-SA-4.0 (share-alike)
- Version: 0c350918f3f29ec754f1181c65cdce76cd6c133c
- Copyright: Yale LILY Lab and the Spider annotators
- Rows: eval_candidates/golden_eval_glue.jsonl: 50, eval_candidates/golden_eval_reserve.jsonl: 27, review_queue/requests.csv: 305, train_sa.jsonl: 4000
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows.

## Stack Overflow (API), office-automation tags

- Source: https://stackoverflow.com
- License: CC BY-SA (per post content_license) (share-alike)
- Version: api-2.3
- Copyright: Stack Exchange, Inc. and the post authors
- Rows: paraphrase_bank.json: 105, review_queue/requests.csv: 315
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows.

## tldr-pages, pinned pre-2023 commit (tag v1.5b, 2021-05-01)

- Source: https://github.com/tldr-pages/tldr
- License: CC-BY-4.0
- Version: 6a058b56fe090debff720d06196c02199ea5644c
- Copyright: tldr-pages contributors
- Rows: paraphrase_bank.json: 128, review_queue/requests.csv: 315
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows.

## WikiSQL, train split (crowd workers' questions)

- Source: https://github.com/salesforce/WikiSQL (Zhong et al., Seq2SQL, arXiv:1709.00103: Mechanical Turk workers paraphrased template questions, other workers checked them)
- License: BSD-3-Clause (below)
- Version: cffb423077756d04c1bac5bcd45167c86903fbcb
- Copyright: Copyright (c) 2017, Salesforce Research
- Rows: prompts/train_more.jsonl.gz: 5000 (each row carries its src_id and url)
- What we changed: question text kept (whitespace collapsed); the release's query written as SQL with quoted column names and the table's own spelling of values; flow added (in-house template). The tables are from Wikipedia; only the column names and values a query names appear here.

```
BSD 3-Clause License

Copyright (c) 2017, Salesforce Research
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## WebArena intents

- Source: https://github.com/web-arena-x/webarena
- License: Apache-2.0
- Version: dce04686a56253aefba7b18a4fa0937cf1dc987b
- Copyright: The WebArena authors (Carnegie Mellon University)
- Rows: review_queue/requests.csv: 80
- What we changed: request text kept or truncated, personal data replaced by placeholders; flow added for train and eval rows. Eval only: never used for training.
