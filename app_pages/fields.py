"""The 13 form fields: labels, units, limits, options and help text. Shared by the app's pages."""
YES_NO = {0: "No", 1: "Yes"}

# The video's sample patient. Codes match the training data (docs/feature_dictionary.md).
SAMPLE = dict(age=50, sex=0, cp=0, trestbps=130, chol=250, fbs=0, restecg=0, thalach=150, exang=0, oldpeak=1.0,
              slope=0, ca=0, thal=1)

# Limits match the CHECK constraints on the predictions table (src/db.py).
GROUPS = {
    "Patient": {
        "age": dict(label="Age", unit="years", min=1, max=120, help="Heart disease risk rises with age."),
        "sex": dict(label="Sex", options={0: "Female", 1: "Male"},
                    help="The model is less certain for women: only 194 of the 918 patients it learned from were women."),
    },
    "Symptoms": {
        "cp": dict(label="Chest pain type",
                   options={0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"},
                   help="Typical angina is chest pain brought on by exertion and eased by rest. Asymptomatic means no "
                        "chest pain. In this data the asymptomatic group had the highest disease rate (79%), because "
                        "many were referred for testing for other reasons and had silent disease."),
        "exang": dict(label="Chest pain during exercise", options=YES_NO,
                      help="Did the patient get chest pain during the treadmill test? 84% of those who did had heart disease."),
    },
    "At rest": {
        "trestbps": dict(label="Resting blood pressure", unit="mm Hg", min=50, max=250,
                         help="The top blood pressure number at rest. Below 120 is normal; 140 or more is high."),
        "chol": dict(label="Cholesterol", unit="mg/dl", min=50, max=700,
                     help="Total cholesterol in the blood. Under 200 is desirable; 240 or more is high."),
        "fbs": dict(label="Fasting blood sugar above 120 mg/dl", options=YES_NO,
                    help="Blood sugar measured after not eating. Above 120 mg/dl can be a sign of diabetes."),
        "restecg": dict(label="Resting ECG",
                        options={0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"},
                        help="The heart's electrical trace at rest. Left ventricular hypertrophy means the main "
                             "pumping chamber has thickened, often from long-term high blood pressure."),
    },
    "Exercise test": {
        "thalach": dict(label="Maximum heart rate", unit="bpm", min=50, max=250,
                        help="The highest heart rate reached on the treadmill. A rough expected maximum is 220 minus age."),
        "oldpeak": dict(label="ST depression", unit="mm", min=-3.0, max=7.0, step=0.1, format="%.1f",
                        help="How far the ST segment of the ECG drops during exercise compared with rest. Bigger drops "
                             "are more worrying. A negative value means it rose."),
        "slope": dict(label="ST slope at peak exercise", options={0: "Upsloping", 1: "Flat", 2: "Downsloping"},
                      help="How the ST segment moves at peak exercise. Upsloping is usually normal; flat or "
                           "downsloping is more worrying."),
    },
    "Imaging": {
        "ca": dict(label="Major vessels narrowed", options={0: "0", 1: "1", 2: "2", 3: "3"},
                   help="How many of the 3 major heart arteries looked narrowed on an X-ray dye test (fluoroscopy)."),
        "thal": dict(label="Thallium stress test", options={1: "Normal", 2: "Fixed defect", 3: "Reversible defect"},
                     help="A scan of blood flow into the heart muscle. A fixed defect is usually scar from a past heart "
                          "attack; a reversible defect means blood flow drops only during exercise."),
    },
}
FIELDS = {name: f for group in GROUPS.values() for name, f in group.items()}


def shown(field: str, value) -> str:
    """The answer as the user saw it: the option's words, or the number with its unit."""
    f = FIELDS[field]
    return f["options"][value] if "options" in f else f"{value:g} {f['unit']}"
