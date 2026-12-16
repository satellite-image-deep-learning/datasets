# Dataset accessibility

Can a new user obtain the advertised dataset and its required labels? Rate one named release at a time, using its best complete, legitimate download route. A colour describes access on the review date. It does not certify data quality, permission to reuse the data or reproducibility of a paper.

| Rating | What a user can expect |
| --- | --- |
| 🟢 Green | The advertised files are available anonymously from a public archive, data platform, institutional service or versioned repository. The download path and required components are clear. |
| 🟡 Yellow | A usable route exists but relies on personal file sharing, a published extraction code, free registration, manual steps or unclear coverage of some components. |
| 🔴 Red | Every identified route to an essential component requires payment, individual approval or a private password, or the component is confirmed unavailable. |
| Unmarked | The entry has not been reviewed, there is too little evidence, or it describes a tool, article or collection of resources. |

## How to decide

1. Identify the release and what it promises. Include imagery, annotations and splits when advertised. Unlabelled imagery needs no labels. A competition can keep test labels private if it clearly offers only the public training and evaluation inputs.
2. Follow the project links to the actual files. Check the publisher's mirrors, dataset card, file list and access instructions. Exclude previews, model checkpoints, experiment outputs and unofficial copies of uncertain provenance. Check the full dataset separately from any sample or mini release.
3. Test access without credentials. Inspect an archive listing or request sample bytes from representative files, including labels where practical. Record what was checked. A landing page alone cannot establish green. A full download is unnecessary. Size and automated multipart downloads alone do not lower a rating.
4. Choose the best route that covers the release. An open Zenodo mirror can make a dataset green even when the project also links to Dropbox. Hugging Face, Kaggle and similar platforms can have different access rules for different releases. Check the files before choosing a colour.
5. If the only route uses Google Drive, Baidu or similar file sharing, use yellow even when the link is public. A password printed in the instructions is yellow. A password or link obtained only by asking the author is red. An automatic free sign-up is yellow.
6. Distinguish uncertainty from a confirmed blocker. A timeout, rate limit or single failed request is insufficient for red. Check alternate routes and record failures. Leave the entry unmarked if no route or restriction can be established.

## Recording a review

Use one row per release in [ACCESSIBILITY.csv](ACCESSIBILITY.csv). Record the catalogue URL, release or revision, review date, delivery platform, access requirements, file checks and limitations, evidence and reuse terms. Link to public instructions for access codes. Never store credentials or temporary signed URLs.

Record data licences separately, including different terms for imagery and labels. Research-only terms or unclear licensing do not change the colour by themselves. Do not assume a code licence covers the dataset.

Place the light before the dataset link in the [README](README.md). Leave green entries free of assessment comments. For yellow and red, append an italic note of 3–10 words naming the obstacle, such as *Baidu download requires the published code.* Keep the full explanation in the CSV. Recheck the evidence when a release or access route changes.
