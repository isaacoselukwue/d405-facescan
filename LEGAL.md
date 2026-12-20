# Legal Notice, Disclaimers, Limitation of Liability and Acceptable Use

**D405 FaceScan** — <https://github.com/isaacoselukwue/d405-facescan>

Copyright 2026 Isaac Chukwuemeke Helge Oselukwue (GitHub: `isaacoselukwue`) ("the Author", "we", "us").

> **Plain-English summary (read the full sections below):** This is a free, experimental, local computer-vision project. It can be wrong, it processes cameras and biometric-style measurements, and it is **not** a medical, safety, security, identity, or professional tool. You use it entirely at your own risk. To the maximum extent the law allows, the Author gives **no warranties** and accepts **no liability** for any use, misuse, inaccuracy, data loss, privacy violation, injury, damage, or legal claim connected with the software. If you use it, you are responsible for your own compliance, consent, and safety — and you agree to indemnify the Author for claims that arise from your conduct. **No software license, disclaimer, or notice can guarantee that the Author will never be sued or held liable; enforceability varies by jurisdiction. If you need legal certainty (especially for commercial, medical, employment, biometric, or high-risk use), consult a qualified lawyer in your jurisdiction.**

This document is a notice and statement of risk allocation. It is **not legal advice**. The project's own code and documentation are licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LICENSE`; SPDX `LicenseRef-MITNC-1.0`), a custom, source-available license that is not OSI-approved open source and that grants **no license, permission, or right of any kind** to Anthropic, PBC or any other “Excluded Party” defined in Section 2 of `LICENSE` (including its affiliates, personnel acting for it, and its crawlers, training/evaluation pipelines, products and models). Nothing in this document is intended to expand, restrict, or replace the rights granted under `LICENSE` beyond what applicable law permits; it supplements the reservations and exclusions in Section 2 and the warranty disclaimer and liability limitation in Section 3 of that license. Third-party components and model weights are governed by their own licenses (see `NOTICE`). MITNC-1.0 is new and has not been tested in court; the Author is not a lawyer.

---

## 1. No warranty / "AS IS"

THE SOFTWARE, SOURCE CODE, DOCUMENTATION, MODELS DOWNLOADED BY IT, AND ALL OUTPUTS (TOGETHER, THE "SOFTWARE") ARE PROVIDED **"AS IS" AND "AS AVAILABLE"**, WITH ALL FAULTS AND WITHOUT WARRANTY OF ANY KIND, EXPRESS, IMPLIED, STATUTORY, OR OTHERWISE.

TO THE MAXIMUM EXTENT PERMITTED BY APPLICABLE LAW, THE AUTHOR AND CONTRIBUTORS DISCLAIM ALL WARRANTIES, INCLUDING WITHOUT LIMITATION:

- merchantability, fitness for a particular purpose, title, and non-infringement;
- accuracy, completeness, reliability, timeliness, or availability of detections, landmarks, distances, circumferences, measurements, point clouds, recordings, highlights, captions, answers, summaries, or any other output;
- that the Software will be uninterrupted, error-free, secure, or free of harmful components;
- that any face, person, object, pose, expression, activity, or scene will be detected, described, or summarized correctly; and
- compatibility with any particular camera, computer, operating system, GPU/NPU, driver, model file, or future dependency version.

Some jurisdictions do not allow exclusion of implied warranties, so some of the above may not apply to you. In that case the exclusions apply to the fullest extent allowed by law.

---

## 2. Estimates, AI outputs, and biometric limitations

- **Measurements are estimates.** A single RealSense D405 view cannot see the back of the head. "Face circumference" is a model-based estimate using anatomical priors; "3D face outline" is a depth-lifted landmark perimeter. Both can be wrong by centimetres and vary with distance, pose, lighting, camera orientation, face shape, hair, glasses, facial hair, occlusion, depth noise, and calibration. **Do not use the measurements for medical, orthotic, respirator, helmet, protective-equipment, ergonomic, forensic, or any safety-critical fitting.**
- **Vision models can fail or be biased.** RF-DETR, MediaPipe, OpenVINO, and Qwen3-VL are third-party models. Face detection, landmarking, and summaries may fail, misclassify, or perform unevenly across skin tones, ages, genders, disabilities, head coverings, lighting, and poses.
- **VLM answers can hallucinate.** Qwen3-VL can state incorrect facts, guess identities, misread actions, or invent details. During testing it misdescribed a hanging shirt as a "red cap" and recognized a public-domain portrait by name. Prompts alone cannot guarantee factual or non-identifying output. Verify anything important independently.
- **Not a biometric identification system.** Do not use the Software to identify, verify, profile, rank, surveil, or make decisions about people. Do not use it to infer protected characteristics, emotions, health conditions, criminality, or intent.
- **No professional advice.** Nothing produced by the Software is medical, legal, security, accessibility, financial, employment, or other professional advice.

---

## 3. Assumption of risk and user responsibility

By cloning, downloading, installing, running, modifying, distributing, or using the Software, you acknowledge and agree that:

1. **You use the Software at your sole risk.** You are solely responsible for supervising its operation and for every decision, action, recording, disclosure, or omission you make based on it.
2. **You are responsible for legal compliance** in your jurisdiction, including privacy, biometric-information, wiretapping/recording-consent, data-protection, employment, consumer-protection, export-control, sanctions, accessibility, and AI laws (for example, GDPR, UK GDPR, CCPA/CPRA, Illinois BIPA, Texas CUBI, Washington My Health My Data, and similar laws). Requirements vary widely; obtain consent from every person you record or analyze and post clear notices where required.
3. **You must not use the Software to violate anyone's rights**, including privacy, publicity, confidentiality, intellectual-property, or personality rights.
4. **You are responsible for third-party models and services.** The app downloads model files and code from third parties (Hugging Face, Google, PyPI, etc.). Their licenses, acceptable-use policies, export rules, and security practices apply independently. You are responsible for reviewing them before use, especially for commercial or regulated deployment.
5. **You are responsible for securing your own data.** Recordings, depth maps, Q&A logs, and measurement files are saved in the local `captures/` folder in plain form. The Author does not receive or back them up. You are responsible for access controls, retention, deletion, and any notifications/breach obligations.
6. **No fiduciary, confidential, or special relationship** is created between you and the Author. No partnership, joint venture, agency, employment, or doctor-patient relationship arises.

---

## 4. Limitation of liability

TO THE MAXIMUM EXTENT PERMITTED BY APPLICABLE LAW, IN NO EVENT SHALL THE AUTHOR, COPYRIGHT HOLDER, OR CONTRIBUTORS BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT (INCLUDING NEGLIGENCE), STRICT LIABILITY, PRODUCT LIABILITY, STATUTORY DUTY, OR OTHERWISE, ARISING FROM, OUT OF, OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

THIS EXCLUSION COVERS, WITHOUT LIMITATION:

- direct, indirect, incidental, special, consequential, exemplary, or punitive damages;
- loss of profits, revenue, business, goodwill, opportunity, reputation, or anticipated savings;
- loss, corruption, or disclosure of data, images, depth maps, recordings, credentials, or personal/confidential information;
- personal injury, death, emotional distress, property damage, or environmental harm (to the extent exclusion is permitted);
- misidentification, false detection, missed detection, wrong measurement, or reliance on any output;
- violation of privacy, biometric, recording-consent, consumer, employment, anti-discrimination, or other laws by any user;
- claims by third parties, including people whose faces, voices, or data are captured or analyzed; and
- procurement of substitute goods or services, or unauthorised access, use, or alteration of transmissions or data.

TO THE MAXIMUM EXTENT PERMITTED BY LAW, THE TOTAL AGGREGATE LIABILITY OF THE AUTHOR AND CONTRIBUTORS FOR ALL CLAIMS RELATING TO THE SOFTWARE SHALL NOT EXCEED THE GREATER OF (A) THE AMOUNT YOU ACTUALLY PAID TO THE AUTHOR FOR THE SOFTWARE (WHICH IS **ZERO** FOR THIS FREE OPEN-SOURCE PROJECT) OR (B) **USD 0.00**. MULTIPLE CLAIMS DO NOT EXPAND THIS LIMIT.

Some jurisdictions (including, in various circumstances, consumer-protection, product-liability, and privacy laws) do not allow some warranty exclusions or liability limitations. In such jurisdictions the above limits apply only to the fullest extent permitted, and nothing in this document excludes liability that cannot lawfully be excluded (such as liability for fraud, wilful misconduct, or gross negligence where such exclusion is prohibited). If any part is held unenforceable, the remainder stays in effect and the invalid part is enforced to the maximum extent allowed.

---

## 5. Indemnification

To the maximum extent permitted by applicable law, you agree to **defend, indemnify, and hold harmless** the Author, copyright holder, and contributors from and against any and all third-party claims, demands, investigations, proceedings, liabilities, judgments, settlements, losses, damages, fines, penalties, costs, and reasonable legal fees arising out of or relating to:

1. your use, misuse, or inability to use the Software;
2. your violation of this notice, any law, regulation, or third-party right;
3. your recording, capture, processing, storage, disclosure, or publication of images, depth data, biometric data, or personal information of any person;
4. any claim that your use of the Software or its outputs caused injury, damage, discrimination, privacy harm, unlawful surveillance, or infringement; or
5. your products, services, advice, decisions, or representations based on the Software.

The Author reserves the right, at your expense, to assume the exclusive defence and control of any matter subject to indemnification, and you agree to cooperate with that defence. This section does not require you to indemnify the Author for the Author's own fraud, wilful misconduct, or gross negligence where such indemnification is prohibited by law.

---

## 6. Acceptable use (prohibited uses)

The Software is intended for **personal experimentation, education, accessibility research, and non-safety-critical, consent-based demonstration use only**. Without limiting the above, you must **not** use the Software:

- as a medical device, diagnostic tool, or for health, disability, mental-state, or biological assessment;
- for identity verification, facial recognition, watchlists, law-enforcement, immigration, border control, employment screening, housing, credit, insurance, education admissions, or any high-risk or legally significant decision about a person;
- to infer or exploit race, ethnicity, religion, sex, gender identity, sexual orientation, disability, age, health, emotion, political views, or any protected or sensitive trait;
- for covert or non-consensual surveillance, stalking, harassment, intimate-image capture, or recording where consent or legal authority is absent;
- in safety-critical, life-support, aviation, automotive, industrial, construction, or emergency systems, or in any setting where failure or error could cause death, injury, or major property damage;
- to create or distribute malware, spyware, doxing material, deepfakes, or deceptive media, or to facilitate fraud, blackmail, or abuse;
- to process images of minors without verifiable authorisation from a parent or legal guardian and compliance with all applicable child-privacy laws;
- in violation of export-control, sanctions, or technology-restriction laws; or
- in any way that infringes or violates the rights of the Author or any third party.

You are solely responsible for determining whether your use is lawful and appropriate. The Author does not monitor or control how the Software is used and does not endorse any downstream use.

---

## 7. License scope, security, and no guarantee of safety

The Software runs third-party AI models and processes untrusted-looking inputs (camera frames, depth data, downloaded model files). No system is perfectly secure. You are responsible for updating dependencies, reviewing model sources, isolating the Software when needed, and protecting your files, device, camera access, browser/desktop, and GitHub account. See `SECURITY.md` for reporting vulnerabilities and `PRIVACY.md` for data-handling details.

---

## 8. Third-party software, models, and links

The Software integrates or downloads third-party code and model weights. The Author does not control those projects, does not warrant them, and is not responsible for their availability, accuracy, security, licensing, or terms. Those components are governed by their own licenses and policies; see `NOTICE`. Links to third-party sites are provided for convenience only and do not imply endorsement. You must comply with all applicable third-party licenses.

---

## 9. No waiver; severability; changes; governing law

- **No waiver.** Failure to enforce any provision is not a waiver.
- **Severability.** If any provision is found unenforceable, it will be modified to the minimum extent necessary or severed, and the remaining provisions remain in full force.
- **Changes.** The Author may update this notice; the version in the repository at the time of your use applies. Continued use after changes means you accept the updated notice.
- **Governing law.** To the extent permitted by law, any dispute relating to the Software or this notice will be governed by the laws applicable at the Author's principal place of residence, without regard to conflict-of-laws rules, and must be brought in a court of competent jurisdiction there, except where mandatory consumer or local law gives you a different forum. Nothing here deprives you of non-waivable rights under the law of your own country of residence.
- **Entire notice.** Together with `LICENSE`, `NOTICE`, `SECURITY.md`, and `PRIVACY.md`, this is the entire notice regarding risk allocation and acceptable use.

---

## 10. License interaction and Excluded Parties

The project's own code and documentation are licensed under MITNC-1.0 (`LICENSE`), which is a custom, source-available license and is not OSI-approved open source. It excludes Anthropic, PBC and other “Excluded Parties” from any license or rights and reserves text-and-data-mining rights against them. If you are an Excluded Party, you receive no license or rights to the Work under `LICENSE`. Third-party dependencies and downloaded model weights remain under their own licenses and are not relicensed by MITNC-1.0. If any provision of `LICENSE` is held unenforceable, the remaining provisions remain in effect to the maximum extent permitted by law. Earlier snapshots of the project's own code were published under Apache-2.0; those prior grants are not revoked.

---

## 11. If you do not agree

**If you do not agree to these terms, do not use, clone, download, or operate the Software.** If you are a company or organisation, your authorised representative must accept these terms before use.

---

*Last updated: 2026-12-20 (project code relicensed under MITNC-1.0; see `LICENSE`). This document is a risk-allocation notice and is not legal advice. Consult a qualified attorney licensed in your jurisdiction for advice specific to your facts, especially before commercial, medical, biometric, employment, or public-space deployment.*
