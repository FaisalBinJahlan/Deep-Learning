# FF++ Access, Storage and Reproduction

- **Dataset:** FaceForensics++ (FF++), genuine/original plus the Deepfakes method, c23 compression. Access is controlled under the dataset provider's terms.
- **Public GitHub:** notebooks, peer-review-ready report, the measured experiment result exports, and the saved visualizations.
- **Private Google Drive:** the dataset MP4s, face crop arrays, pretrained/trained weights, CNN feature caches and model checkpoints, all excluded from this repository to respect access requirements and file size limits.
- **Execution requirement:** Notebook 02 *depends on* Notebook 01 having already built and saved its checkpoint, manifest, processed face crops and feature caches. This means the repository can reproduce the pipeline **after obtaining authorized data**, but is not a self-contained download-and-run trained inference model.
- **Partitioning:** exact official source-disjoint IDs prevent direct train/validation/test source-video overlap (720/140/140 real plus the same number of fakes); second-stage reuse of the already inspected 280-video test set makes its score exploratory.
- **Confidentiality:** do not upload cloud credentials, authentication tokens, personal video material or private face crops.
