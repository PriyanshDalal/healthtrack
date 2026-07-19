import os

from dotenv import load_dotenv
from google import genai

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session
)

from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from werkzeug.utils import secure_filename

import joblib
import pandas as pd


# ==================================================
# ENVIRONMENT VARIABLES
# ==================================================

load_dotenv(override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

gemini_client = genai.Client(
    api_key=GEMINI_API_KEY
)


# ==================================================
# APP CONFIGURATION
# ==================================================

app = Flask(__name__)

app.config["SECRET_KEY"] = os.getenv(
    "FLASK_SECRET_KEY",
    "healthtrack-development-secret-key"
)

# SQLite Database
app.config["SQLALCHEMY_DATABASE_URI"] = (
    "sqlite:///healthtrack.db"
)

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False


# ==================================================
# PROFILE IMAGE UPLOAD CONFIGURATION
# ==================================================

app.config["UPLOAD_FOLDER"] = os.path.join(
    "static",
    "uploads",
    "profile"
)

# Maximum upload size = 5 MB
app.config["MAX_CONTENT_LENGTH"] = (
    5 * 1024 * 1024
)

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp"
}

# Automatically create upload folder if missing
os.makedirs(
    app.config["UPLOAD_FOLDER"],
    exist_ok=True
)


# ==================================================
# DATABASE INITIALIZATION
# ==================================================

db = SQLAlchemy(app)

migrate = Migrate(
    app,
    db
)


# ==================================================
# USER MODEL
# ==================================================

class User(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    name = db.Column(
        db.String(100),
        nullable=False
    )

    email = db.Column(
        db.String(120),
        unique=True,
        nullable=False
    )

    password = db.Column(
        db.String(255),
        nullable=False
    )

    # Optional phone number
    phone = db.Column(
        db.String(20),
        nullable=True
    )

    # Stores uploaded profile image filename
    profile_image = db.Column(
        db.String(255),
        nullable=True
    )


# ==================================================
# ASSESSMENT MODEL
# ==================================================

class Assessment(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False
    )

    age = db.Column(
        db.Float,
        nullable=False
    )

    trestbps = db.Column(
        db.Float,
        nullable=False
    )

    chol = db.Column(
        db.Float,
        nullable=False
    )

    thalach = db.Column(
        db.Float,
        nullable=False
    )

    risk_level = db.Column(
        db.String(50),
        nullable=False
    )

    probability = db.Column(
        db.Float,
        nullable=False
    )

    created_at = db.Column(
        db.DateTime,
        default=db.func.current_timestamp()
    )


# ==================================================
# CREATE DATABASE TABLES
# ==================================================

with app.app_context():

    db.create_all()


# ==================================================
# LOAD MACHINE LEARNING MODEL
# ==================================================

model = joblib.load(
    "model/heart_disease_model.pkl"
)


# ==================================================
# HOME PAGE
# ==================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ==================================================
# REGISTER
# ==================================================

@app.route(
    "/register",
    methods=["GET", "POST"]
)
def register():

    if "user_id" in session:

        return redirect(
            url_for("dashboard")
        )

    if request.method == "POST":

        name = request.form[
            "name"
        ].strip()

        email = request.form[
            "email"
        ].strip().lower()

        password = request.form[
            "password"
        ]

        existing_user = User.query.filter_by(
            email=email
        ).first()

        if existing_user:

            flash(
                "An account with this email already exists."
            )

            return redirect(
                url_for("register")
            )

        hashed_password = generate_password_hash(
            password
        )

        new_user = User(
            name=name,
            email=email,
            password=hashed_password,
            phone=None,
            profile_image=None
        )

        db.session.add(
            new_user
        )

        db.session.commit()

        flash(
            "Account created successfully. Please sign in."
        )

        return redirect(
            url_for("login")
        )

    return render_template(
        "register.html"
    )


# ==================================================
# LOGIN
# ==================================================

@app.route(
    "/login",
    methods=["GET", "POST"]
)
def login():

    if "user_id" in session:

        return redirect(
            url_for("dashboard")
        )

    if request.method == "POST":

        email = request.form[
            "email"
        ].strip().lower()

        password = request.form[
            "password"
        ]

        user = User.query.filter_by(
            email=email
        ).first()

        if user and check_password_hash(
            user.password,
            password
        ):

            session[
                "user_id"
            ] = user.id

            session[
                "user_name"
            ] = user.name

            return redirect(
                url_for("dashboard")
            )

        flash(
            "Invalid email or password."
        )

    return render_template(
        "login.html"
    )


# ==================================================
# LOGOUT
# ==================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("home")
    )


# ==================================================
# USER PROFILE
# ==================================================

@app.route(
    "/profile",
    methods=["GET", "POST"]
)
def profile():

    # Login required
    if "user_id" not in session:

        flash(
            "Please sign in to view your profile."
        )

        return redirect(
            url_for("login")
        )

    # Get current logged-in user
    user = db.session.get(
        User,
        session["user_id"]
    )

    if not user:

        session.clear()

        return redirect(
            url_for("login")
        )


    # ==================================================
    # UPDATE PROFILE
    # ==================================================

    if request.method == "POST":

        name = request.form.get(
            "name",
            ""
        ).strip()

        phone = request.form.get(
            "phone",
            ""
        ).strip()


        # Name validation
        if not name:

            flash(
                "Name cannot be empty."
            )

            return redirect(
                url_for("profile")
            )


        # Update basic information
        user.name = name

        user.phone = (
            phone
            if phone
            else None
        )


        # ==================================================
        # REMOVE CURRENT PROFILE PHOTO
        # ==================================================

        if request.form.get(
            "remove_photo"
        ) == "1":

            if user.profile_image:

                old_photo_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    user.profile_image
                )

                if os.path.exists(
                    old_photo_path
                ):

                    os.remove(
                        old_photo_path
                    )

            user.profile_image = None


        # ==================================================
        # UPLOAD / CHANGE PROFILE PHOTO
        # ==================================================

        profile_photo = request.files.get(
            "profile_photo"
        )


        if (
            profile_photo
            and profile_photo.filename
        ):

            original_filename = secure_filename(
                profile_photo.filename
            )

            extension = (
                original_filename
                .rsplit(".", 1)[1]
                .lower()
                if "." in original_filename
                else ""
            )


            # Check allowed file extension
            if extension not in ALLOWED_EXTENSIONS:

                flash(
                    "Please upload a PNG, JPG, JPEG or WEBP image."
                )

                return redirect(
                    url_for("profile")
                )


            # Unique filename for current user
            filename = (
                f"user_{user.id}_profile."
                f"{extension}"
            )


            # Delete previous photo if user has one
            if user.profile_image:

                old_photo_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    user.profile_image
                )

                if os.path.exists(
                    old_photo_path
                ):

                    os.remove(
                        old_photo_path
                    )


            # Save new photo
            photo_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            profile_photo.save(
                photo_path
            )

            # Save filename in database
            user.profile_image = filename


        # Save all profile changes
        db.session.commit()


        # Update session name
        session[
            "user_name"
        ] = user.name


        flash(
            "Profile updated successfully."
        )

        return redirect(
            url_for("profile")
        )


    # ==================================================
    # SHOW PROFILE PAGE
    # ==================================================

    return render_template(
        "profile.html",
        user=user
    )


# ==================================================
# ASSESSMENT PAGE
# ==================================================

@app.route("/assessment")
def assessment():

    if "user_id" not in session:

        flash(
            "Please sign in to start your health assessment."
        )

        return redirect(
            url_for("login")
        )

    user = db.session.get(
        User,
        session["user_id"]
    )

    if not user:

        session.clear()

        return redirect(
            url_for("login")
        )

    return render_template(
        "assessment.html",
        user=user
    )


# ==================================================
# ML PREDICTION
# ==================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    if "user_id" not in session:

        flash(
            "Please sign in to continue."
        )

        return redirect(
            url_for("login")
        )


    # ==================================================
    # GET ALL 13 ML FEATURES
    # ==================================================

    input_data = {

        "age":
            float(request.form["age"]),

        "sex":
            float(request.form["sex"]),

        "cp":
            float(request.form["cp"]),

        "trestbps":
            float(request.form["trestbps"]),

        "chol":
            float(request.form["chol"]),

        "fbs":
            float(request.form["fbs"]),

        "restecg":
            float(request.form["restecg"]),

        "thalach":
            float(request.form["thalach"]),

        "exang":
            float(request.form["exang"]),

        "oldpeak":
            float(request.form["oldpeak"]),

        "slope":
            float(request.form["slope"]),

        "ca":
            float(request.form["ca"]),

        "thal":
            float(request.form["thal"])

    }


    # ==================================================
    # CONVERT INPUT INTO DATAFRAME
    # ==================================================

    input_df = pd.DataFrame(
        [input_data]
    )


    # ==================================================
    # MACHINE LEARNING PREDICTION
    # ==================================================

    prediction = model.predict(
        input_df
    )[0]

    probabilities = model.predict_proba(
        input_df
    )[0]

    risk_probability = round(
        probabilities[1] * 100,
        1
    )


    # ==================================================
    # ML RESULT INFORMATION
    # ==================================================

    if prediction == 1:

        risk_level = "Elevated"

        result_message = (
            "The model identified a pattern associated "
            "with an elevated heart disease risk "
            "in the dataset."
        )

    else:

        risk_level = "Lower"

        result_message = (
            "The model identified a pattern associated "
            "with a lower heart disease risk "
            "in the dataset."
        )


    # ==================================================
    # RULE-BASED INDICATOR ANALYSIS
    # ==================================================

    risk_factors = []


    # RESTING BLOOD PRESSURE

    if input_data["trestbps"] >= 140:

        risk_factors.append({

            "name":
                "Resting Blood Pressure",

            "status":
                "Needs Attention",

            "message":
                "Your entered resting blood pressure "
                "is relatively high."

        })

    elif input_data["trestbps"] >= 120:

        risk_factors.append({

            "name":
                "Resting Blood Pressure",

            "status":
                "Can Improve",

            "message":
                "Your entered resting blood pressure "
                "is above the lower range."

        })

    else:

        risk_factors.append({

            "name":
                "Resting Blood Pressure",

            "status":
                "Good",

            "message":
                "Your entered resting blood pressure "
                "is within a lower range."

        })


    # CHOLESTEROL

    if input_data["chol"] >= 240:

        risk_factors.append({

            "name":
                "Cholesterol",

            "status":
                "Needs Attention",

            "message":
                "Your entered cholesterol value "
                "is relatively high."

        })

    elif input_data["chol"] >= 200:

        risk_factors.append({

            "name":
                "Cholesterol",

            "status":
                "Can Improve",

            "message":
                "Your entered cholesterol value "
                "is in a borderline range."

        })

    else:

        risk_factors.append({

            "name":
                "Cholesterol",

            "status":
                "Good",

            "message":
                "Your entered cholesterol value "
                "is within a lower range."

        })


    # EXERCISE-INDUCED ANGINA

    if input_data["exang"] == 1:

        risk_factors.append({

            "name":
                "Exercise-Induced Angina",

            "status":
                "Needs Attention",

            "message":
                "You indicated exercise-induced angina "
                "in the assessment."

        })

    else:

        risk_factors.append({

            "name":
                "Exercise-Induced Angina",

            "status":
                "Good",

            "message":
                "No exercise-induced angina "
                "was indicated."

        })


    # FASTING BLOOD SUGAR

    if input_data["fbs"] == 1:

        risk_factors.append({

            "name":
                "Fasting Blood Sugar",

            "status":
                "Can Improve",

            "message":
                "The entered fasting blood sugar "
                "category is above 120 mg/dL."

        })

    else:

        risk_factors.append({

            "name":
                "Fasting Blood Sugar",

            "status":
                "Good",

            "message":
                "The entered fasting blood sugar "
                "category is 120 mg/dL or below."

        })


    # ==================================================
    # SAVE ASSESSMENT TO DATABASE
    # ==================================================

    new_assessment = Assessment(

        user_id=session["user_id"],

        age=input_data["age"],

        trestbps=input_data["trestbps"],

        chol=input_data["chol"],

        thalach=input_data["thalach"],

        risk_level=risk_level,

        probability=risk_probability

    )

    db.session.add(
        new_assessment
    )

    db.session.commit()


    # ==================================================
    # SAVE CURRENT RESULT CONTEXT FOR GEMINI AI
    # ==================================================

    session["latest_result"] = {

        "risk_level":
            risk_level,

        "probability":
            risk_probability,

        "age":
            input_data["age"],

        "blood_pressure":
            input_data["trestbps"],

        "cholesterol":
            input_data["chol"],

        "max_heart_rate":
            input_data["thalach"],

        "fasting_blood_sugar":
            input_data["fbs"],

        "exercise_induced_angina":
            input_data["exang"]

    }


    # ==================================================
    # SHOW RESULT PAGE
    # ==================================================

    user = db.session.get(
    User,
    session["user_id"]
)

    return render_template(

    "result.html",

    user=user,

    risk_level=risk_level,

    probability=risk_probability,

    message=result_message,

    data=input_data,

    risk_factors=risk_factors,

    ai_response=None,

    ai_question=None

)


# ==================================================
# USER DASHBOARD
# ==================================================

@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:

        flash(
            "Please sign in to view your dashboard."
        )

        return redirect(
            url_for("login")
        )


    user = db.session.get(
        User,
        session["user_id"]
    )


    if not user:

        session.clear()

        return redirect(
            url_for("login")
        )


    assessments = Assessment.query.filter_by(

        user_id=session["user_id"]

    ).order_by(

        Assessment.created_at.desc()

    ).all()


    total_assessments = len(
        assessments
    )


    latest_assessment = (

        assessments[0]

        if assessments

        else None

    )


    chart_assessments = list(
        reversed(assessments)
    )


    chart_labels = [

        assessment.created_at.strftime(
            "%d %b"
        )

        for assessment
        in chart_assessments

    ]


    chart_probabilities = [

        assessment.probability

        for assessment
        in chart_assessments

    ]


    return render_template(

        "dashboard.html",

        user=user,

        assessments=assessments,

        total_assessments=total_assessments,

        latest_assessment=latest_assessment,

        chart_labels=chart_labels,

        chart_probabilities=chart_probabilities

    )


# ==================================================
# GENERAL AI ASSISTANT
# ==================================================

@app.route(
    "/ai-assistant",
    methods=["GET", "POST"]
)
def ai_assistant():

    if "user_id" not in session:

        flash(
            "Please sign in to use the AI Assistant."
        )

        return redirect(
            url_for("login")
        )


    ai_response = None

    user_question = None


    if request.method == "POST":

        user_question = request.form.get(
            "question",
            ""
        ).strip()


        if user_question:

            try:

                system_context = """
You are HealthTrack AI, an educational health-awareness assistant.

Your role is to explain general health and heart-health concepts
in simple, easy-to-understand language.

Important rules:

1. Do not claim to diagnose any medical condition.
2. Do not prescribe medications.
3. Do not tell users to stop or change prescribed medication.
4. Clearly distinguish educational information from medical advice.
5. If the user describes potentially serious or emergency symptoms,
   advise them to seek urgent professional medical care.
6. Do not claim that HealthTrack machine learning predictions
   are medical diagnoses.
7. Keep answers concise and easy to understand.
8. Encourage consultation with qualified healthcare professionals
   when appropriate.
"""

                prompt = f"""
{system_context}

User question:

{user_question}
"""


                response = (
                    gemini_client.models.generate_content(
                        model="gemini-3.5-flash",
                        contents=prompt
                    )
                )


                ai_response = response.text


            except Exception as error:

                print(
                    "Gemini API Error:",
                    error
                )

                ai_response = (
                    "The AI Assistant is temporarily unavailable. "
                    "Please try again later."
                )


    return render_template(

        "ai_assistant.html",

        ai_response=ai_response,

        user_question=user_question

    )


# ==================================================
# RESULT-AWARE AI ASSISTANT
# ==================================================

@app.route(
    "/result-ai",
    methods=["POST"]
)
def result_ai():

    if "user_id" not in session:

        flash(
            "Please sign in to use the AI Assistant."
        )

        return redirect(
            url_for("login")
        )


    result_context = session.get(
        "latest_result"
    )


    if not result_context:

        flash(
            "Please complete an assessment first."
        )

        return redirect(
            url_for("assessment")
        )


    user_question = request.form.get(
        "question",
        ""
    ).strip()


    if not user_question:

        return redirect(
            url_for("assessment")
        )


    # ==================================================
    # RECREATE RESULT DATA
    # ==================================================

    data = {

        "age":
            result_context["age"],

        "trestbps":
            result_context["blood_pressure"],

        "chol":
            result_context["cholesterol"],

        "thalach":
            result_context["max_heart_rate"],

        "fbs":
            result_context["fasting_blood_sugar"],

        "exang":
            result_context["exercise_induced_angina"]

    }


    risk_level = result_context[
        "risk_level"
    ]

    risk_probability = result_context[
        "probability"
    ]


    if risk_level == "Elevated":

        result_message = (
            "The model identified a pattern associated "
            "with an elevated heart disease risk "
            "in the dataset."
        )

    else:

        result_message = (
            "The model identified a pattern associated "
            "with a lower heart disease risk "
            "in the dataset."
        )


    # ==================================================
    # RECREATE RISK FACTORS
    # ==================================================

    risk_factors = []


    # Blood Pressure

    if data["trestbps"] >= 140:

        risk_factors.append({

            "name":
                "Resting Blood Pressure",

            "status":
                "Needs Attention",

            "message":
                "Your entered resting blood pressure "
                "is relatively high."

        })

    elif data["trestbps"] >= 120:

        risk_factors.append({

            "name":
                "Resting Blood Pressure",

            "status":
                "Can Improve",

            "message":
                "Your entered resting blood pressure "
                "is above the lower range."

        })

    else:

        risk_factors.append({

            "name":
                "Resting Blood Pressure",

            "status":
                "Good",

            "message":
                "Your entered resting blood pressure "
                "is within a lower range."

        })


    # Cholesterol

    if data["chol"] >= 240:

        risk_factors.append({

            "name":
                "Cholesterol",

            "status":
                "Needs Attention",

            "message":
                "Your entered cholesterol value "
                "is relatively high."

        })

    elif data["chol"] >= 200:

        risk_factors.append({

            "name":
                "Cholesterol",

            "status":
                "Can Improve",

            "message":
                "Your entered cholesterol value "
                "is in a borderline range."

        })

    else:

        risk_factors.append({

            "name":
                "Cholesterol",

            "status":
                "Good",

            "message":
                "Your entered cholesterol value "
                "is within a lower range."

        })


    # Exercise-Induced Angina

    if data["exang"] == 1:

        risk_factors.append({

            "name":
                "Exercise-Induced Angina",

            "status":
                "Needs Attention",

            "message":
                "You indicated exercise-induced angina "
                "in the assessment."

        })

    else:

        risk_factors.append({

            "name":
                "Exercise-Induced Angina",

            "status":
                "Good",

            "message":
                "No exercise-induced angina "
                "was indicated."

        })


    # Fasting Blood Sugar

    if data["fbs"] == 1:

        risk_factors.append({

            "name":
                "Fasting Blood Sugar",

            "status":
                "Can Improve",

            "message":
                "The entered fasting blood sugar "
                "category is above 120 mg/dL."

        })

    else:

        risk_factors.append({

            "name":
                "Fasting Blood Sugar",

            "status":
                "Good",

            "message":
                "The entered fasting blood sugar "
                "category is 120 mg/dL or below."

        })


    # ==================================================
    # ASK GEMINI AI
    # ==================================================

    try:

        prompt = f"""
You are HealthTrack AI, an educational heart-health awareness assistant.

The user has completed a machine-learning-based heart health assessment.

Assessment context:

Risk Estimate: {risk_level}
Model Score: {risk_probability}%
Age: {data['age']} years
Resting Blood Pressure: {data['trestbps']} mmHg
Cholesterol: {data['chol']} mg/dL
Maximum Heart Rate: {data['thalach']} bpm
Fasting Blood Sugar Dataset Category: {data['fbs']}
Exercise-Induced Angina Dataset Category: {data['exang']}

User Question:

{user_question}

Instructions:

1. Explain the assessment information in simple language.
2. Use the values only as context for educational explanation.
3. Do not diagnose heart disease or any medical condition.
4. Do not claim that the model score represents the user's exact medical risk.
5. Do not prescribe medication.
6. Do not recommend stopping or changing medication.
7. Provide general health-awareness information where appropriate.
8. If serious or emergency symptoms are described, advise the user
   to seek urgent professional medical care.
9. Clearly state when appropriate that HealthTrack is an educational
   tool and its ML result is not a medical diagnosis.
10. Keep the answer concise and easy to understand.
"""


        response = (
            gemini_client.models.generate_content(
                model="gemini-3.5-flash",
                contents=prompt
            )
        )


        ai_response = response.text


    except Exception as error:

        print(
            "Result AI Error:",
            error
        )

        ai_response = (
            "HealthTrack AI is temporarily unavailable. "
            "Please try again later."
        )


    # ==================================================
    # RETURN TO SAME RESULT PAGE
    # ==================================================

    user = db.session.get(
    User,
    session["user_id"]
)

    return render_template(

    "result.html",

    user=user,

    risk_level=risk_level,

    probability=risk_probability,

    message=result_message,

    data=data,

    risk_factors=risk_factors,

    ai_response=ai_response,

    ai_question=user_question

)


# ==================================================
# RUN FLASK APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )