# FemCare AI

> An AI-powered women's health and wellness application designed to provide a personalized and accessible digital experience.

## About the Project

FemCare AI is a women's health and wellness application that focuses on combining technology with personalized health support. The platform is designed to provide users with a structured and user-friendly space to access relevant information, track wellness-related details, and interact with AI-powered features.

The project aims to make digital health support more accessible by integrating modern web technologies with AI-driven functionality.

## Features

- Personalized user experience
- AI-powered assistance
- Women's health and wellness support
- Health-related information and guidance
- User-friendly interface
- Responsive web design

## Tech Stack

**Frontend**
- HTML
- CSS
- JavaScript

**Backend**
- Python

**AI / Machine Learning**
- AI-powered integration

> Additional technologies and frameworks can be added based on the final implementation.

## Project Objective

The objective of FemCare AI is to explore how Artificial Intelligence and web technologies can be combined to create a more accessible, personalized, and user-focused digital platform for women's health and wellness.

## Key Highlights

- Combines **AI and web development**
- Focuses on a real-world problem domain
- Designed with a user-centered approach
- Demonstrates the integration of intelligent features into a web application

## What I Learned

Through FemCare AI, I gained experience in:

- Designing a user-focused application
- Building and structuring web application interfaces
- Integrating AI-powered functionality
- Working with frontend and backend concepts
- Problem-solving and feature development
- Developing a project from idea to implementation

## Future Enhancements

- More personalized AI recommendations
- Enhanced health and wellness tracking
- Advanced data insights and analytics
- Improved AI assistance
- Notifications and reminders
- Additional personalization features

## Author

**Manasa K S**

Final-Year Computer Science and Engineering Student  
Aspiring Software Developer | Python | Web Development | AI/ML

---

If you found this project interesting, feel free to ⭐ the repository.

## Fifth screening: Endometriosis (academic demonstration)

The Flask assessment now includes optional endometriosis screening for adults aged 18+. Select it on the health assessment page and answer nine Yes/No questions about symptoms in the previous month. The result, dashboard and profile display the experimental classifier score. A skipped screening is stored as a blank (NULL) rather than 0%. Starting the app with `python app.py` automatically adds the new SQLite columns to an existing database without deleting rows.

**This model is not clinically validated; its score is not a person's probability of having endometriosis, cannot diagnose or exclude the condition and must not be used to make clinical decisions.** Persistent or disruptive symptoms deserve a clinician's assessment regardless of the output.

### Random Forest training

- Dataset: [public research workbook mirror](https://github.com/TristanLecourtois/endodetect-based-on-symptoms/blob/main/data/dataset.xlsx). The workbook contains 886 binary symptom survey records (474 positive labels, 412 negative labels). These counts and symptom descriptions match [Self-report symptom-based endometriosis prediction using machine learning (Scientific Reports, 2023)](https://doi.org/10.1038/s41598-023-32761-8). The original paper provides data upon request, and the mirror's independent authorization/provenance has not been verified; no respondent records or identifiers are included in this repository.
- Labels: reported endometriosis diagnosis versus no reported diagnosis (not medically confirmed disease absence). The survey used self-selected adult Facebook respondents. Selection and label bias limit generalization.
- Features: menstrual pain, heavy menstrual bleeding, pelvic pain, irregular/missed periods, painful bowel movements, painful urination, fatigue, lower back pain, bloating.
- Algorithm: 100-tree Random Forest, maximum depth 6, minimum leaf size 4, balanced class weights, random seed 42.
- Evaluation: one approximately 80/20 stratified group split; identical full symptom patterns cannot cross partitions. Training: 709; holdout: 177. Holdout accuracy **89.83%**, balanced accuracy **90.19%**, ROC-AUC **0.9576**. Confusion matrix (actual rows, predicted columns, class order 0/1): [[78, 4], [14, 81]]. This is internal dataset evaluation only, not real-world clinical accuracy.
- Runtime: `endometriosis_model.json` contains the trained forest's outputs for all 512 possible binary answer combinations. This exactly reproduces the model scores without pickle-version incompatibility. `endometriosis_model.py` trains and exports both JSON and a compressed scikit-learn pickle. The score is the classifier's rounded class-1 output; the higher/lower display band is based on 50% for demonstration, not a clinical threshold.

To run the existing app, no additional dependency beyond its current Python packages is necessary:

```powershell
python app.py
```

To retrain, obtain the workbook from its original source with appropriate permission, then run:

```powershell
python -m pip install openpyxl
python endometriosis_model.py path/to/dataset.xlsx
```

The new model is independent of the diabetes, PCOS, anemia and thyroid models. The Android Health Connect sync client and weekly wellness tracker remain unchanged.

**Session security:** Flask uses the `FEMCARE_SECRET_KEY` environment variable if set, otherwise it generates a fresh key at startup. Existing sessions will need to log in again after restarting. Do not commit secret keys or real health databases.

## Personalized diet filtering

The 72-recipe library is filtered **before** the existing health-goal scoring:
- Vegetarian: vegetarian and plant-based recipes only (no eggs, fish or meat).
- Vegan: plant-based subset (no dairy, eggs, honey, fish or meat).
- Eggetarian: egg-category recipes only; non-vegetarian: non-vegetarian-category recipes only, as requested. Each diet has all five meal slots when unrestricted.
- Ten allergy options plus comma-separated custom restrictions and disliked foods are checked against the recipe name, ingredients and instructions, including recognized food aliases. Ordinary oats are conservatively excluded for gluten restrictions; nuts conservatively includes peanuts and coconut; seed restrictions include named seed spices.
- If nothing matches, a meal slot is explicitly unavailable rather than silently substituting an unsuitable recipe. Existing saved preferences and allergies are prefilled when reopening the assessment.
- The same restrictions apply to recipe-detail links and the optional Sattvic meal suggestions. The dashboard and Diet page count only eligible meal slots for current meal progress.
- The app does not certify allergen-free food: ingredient labels, substitutions, unspecified ingredients and kitchen cross-contact must be checked independently. Health risk scoring cannot override dietary restrictions. Endometriosis remains an experimental classifier; it does not prescribe a therapeutic diet.

Run the regression and filter tests from the project directory:

```powershell
python -m unittest discover -s tests -v
```
