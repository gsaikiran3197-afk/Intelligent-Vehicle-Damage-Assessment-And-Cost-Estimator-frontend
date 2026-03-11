from flask import Flask, render_template, redirect, url_for, flash, request, session
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, login_user, login_required, current_user, logout_user

# Initialize Flask app and configure the database
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'

# Initialize extensions
db = SQLAlchemy(app)
bcrypt = Bcrypt(app)

# Initialize Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)  # Initialize the login manager with your app
login_manager.login_view = 'login'  # Set the view for users to log in when not authenticated

# Model for User table in the database
class User(db.Model, UserMixin):  # Inherit from UserMixin for Flask-Login integration
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    age = db.Column(db.Integer, nullable=False)
    gender = db.Column(db.String(1), nullable=False)
    mobile = db.Column(db.String(15), nullable=False)
    vehicle_damages = db.relationship('VehicleDamage', backref='user', lazy=True)

# User loader function for Flask-Login
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Routes for pages
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        if email == 'admin@gmail.com' and password == 'admin':
            return redirect(url_for('admin'))

        user = User.query.filter_by(email=email).first()
        if user and bcrypt.check_password_hash(user.password, password):
            login_user(user)  # Use Flask-Login's login_user function
            session['user_id'] = user.id  # Store user ID in session
            return redirect(url_for('home'))
        else:
            flash('Invalid email or password.', 'danger')
    return render_template('auth.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        age = request.form.get('age')
        gender = request.form.get('gender')
        mobile = request.form.get('mobile')

        # Age validation
        if not age.isdigit() or int(age) <= 0 or int(age) > 120:
            flash('Please enter a valid age between 1 and 120.', 'danger')
            return render_template('auth.html')

        if len(mobile) != 10 or not mobile.isdigit():
            flash('Mobile number must be exactly 10 digits.', 'danger')
            return render_template('auth.html')

        if User.query.filter_by(email=email).first():
            flash('Email address already in use. Please choose a different one.', 'danger')
            return render_template('auth.html')

        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('auth.html')

        if len(password) < 8:
            flash('Password must be at least 8 characters long.', 'danger')
            return render_template('auth.html')

        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
        new_user = User(username=username, email=email, password=hashed_password, age=age, gender=gender, mobile=mobile)
        db.session.add(new_user)
        db.session.commit()

        flash('Registration successful! You can now log in.', 'success')
        return redirect(url_for('login'))
    return render_template('auth.html')

@app.route('/home')
@login_required
def home():
    return render_template('home.html')


from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
# YOLO model paths
MODEL_PATHS = {
    "2wheeler": r'2_best.pt',
    "4wheeler": r'4_best.pt',
    "6wheeler": r'6_best.pt'
}
# Updated PARTS_COST dictionary with lowercase damage keys to match YOLO model output
PARTS_COST = {
    "2wheeler": {
        "Hero Splendor": {'broken': 50000, 'Scratch': 1500, 'headlight': 2500, 'seat': 1500, 'tire': 800, 'mirror': 300},
        "Honda Activa": {'broken': 48000, 'Scratch': 1400, 'headlight': 2300, 'seat': 1400, 'tire': 700, 'mirror': 250},
        "Honda Shine": {'broken': 49000, 'Scratch': 1450, 'headlight': 2400, 'seat': 1450, 'tire': 750, 'mirror': 280},
        "Bajaj Pulsar": {'broken': 48000, 'Scratch': 1400, 'headlight': 2300, 'seat': 1400, 'tire': 700, 'mirror': 250},
        "TVS Jupiter": {'broken': 49000, 'Scratch': 1450, 'headlight': 2400, 'seat': 1450, 'tire': 750, 'mirror': 280}
    },
    "4wheeler": {
        "Maruti Suzuki: Swift": {'bumper': 8000, 'fender': 6000, 'front-windshield': 7000, 'rear-windshield': 7000, 'side-mirror': 1500,
                                'side-screen': 2000, 'door': 13000, 'headlamp': 2900, 'hood': 4000},
        "Tata Motors: Nexon": {'bumper': 8500, 'fender': 6200, 'front-windshield': 7100, 'rear-windshield': 7100, 'side-mirror': 1600,
                               'side-screen': 2100, 'door': 13500, 'headlamp': 3000, 'hood': 4200},
        "Hyundai: Creta": {'bumper': 9000, 'fender': 6500, 'front-windshield': 7200, 'rear-windshield': 7200, 'side-mirror': 1700,
                           'side-screen': 2200, 'door': 14000, 'headlamp': 3100, 'hood': 4400},
        "Mahindra: Scorpio": {'bumper': 9000, 'fender': 6500, 'front-windshield': 7200, 'rear-windshield': 7200, 'side-mirror': 1700,
                              'side-screen': 2200, 'door': 14000, 'headlamp': 3100, 'hood': 4400},
        "Toyota: Innova Crysta": {'bumper': 9000, 'fender': 6500, 'front-windshield': 7200, 'rear-windshield': 7200, 'side-mirror': 1700,
                                  'side-screen': 2200, 'door': 14000, 'headlamp': 3100, 'hood': 4400}
    },
    "6wheeler": {
            "Bharat Benz 1923C Tipper": {'Rearlamp -L- - damaged':1000,'Rearlamp -R- - damaged':1000,'Sideboard -L- - damaged':1500,'Sideboard -R- - damaged':1500},

        "Tata LPT 1916": {'Rearlamp -L- - damaged':1200,'Rearlamp -R- - damaged':1200,'Sideboard -L- - damaged':1700,'Sideboard -R- - damaged':1700},

        "Tata Signa 1918.k": {'Rearlamp -L- - damaged':1100,'Rearlamp -R- - damaged':1100,'Sideboard -L- - damaged':1600,'Sideboard -R- - damaged':1600},

         "Mahindra Furio 16 Truck": {'Rearlamp -L- - damaged':1200,'Rearlamp -R- - damaged':1200,'Sideboard -L- - damaged':1700,'Sideboard -R- - damaged':1700},
                                                              
        "Bharat Benz 1415RE Truck": {'Rearlamp -L- - damaged':1100,'Rearlamp -R- - damaged':1100,'Sideboard -L- - damaged':1600,'Sideboard -R- - damaged':1600}
    }
}

def load_yolo_model(vehicle_type):
    model_path = MODEL_PATHS.get(vehicle_type)
    if model_path:
        return YOLO(model_path)
    return None

def draw_bounding_boxes(image, results, class_names):
    
    color = (0, 0, 255) 

    if not isinstance(image, np.ndarray):
        image = np.array(image)[:, :, ::-1]  

    for box, cls in zip(results[0].boxes.xyxy, results[0].boxes.cls):
        x1, y1, x2, y2 = map(int, box.tolist())  
        cls = int(cls) 
        label = class_names[cls]  

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        label_width, label_height = label_size
        text_x = x1 + 5
        text_y = y1 + label_height + 5
        text_y = min(image.shape[0] - 5, max(text_y, 0))

        cv2.rectangle(image, (x1, y1 - label_height - 5),
                      (x1 + label_width + 10, y1), color, -1)

        cv2.putText(image, label, (text_x, text_y - label_height),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    return image


from datetime import datetime
from flask_login import current_user

class VehicleDamage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    vehicle_type = db.Column(db.String(100), nullable=False)
    vehicle_brand = db.Column(db.String(100), nullable=False)
    detected_damage = db.Column(db.String(100), nullable=False)
    cost = db.Column(db.Float, nullable=False)
    total_cost = db.Column(db.Float, nullable=False)
    image_path = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)

    def __repr__(self):
        return f"<VehicleDamage {self.vehicle_type}, {self.vehicle_brand}>"


from flask import Flask, render_template, redirect, url_for, flash, request, send_file
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import os
from io import BytesIO

from PIL import Image as PILImage  # Correct Image import from PIL for opening
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from datetime import datetime
import numpy as np
import cv2

def generate_pdf(vehicle_type, brand, damage_details, total_cost, image_path):
    # Generate a unique filename for the PDF
    pdf_filename = f"static/result_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}.pdf"
    
    # Create a PDF document using SimpleDocTemplate for better control over the layout
    doc = SimpleDocTemplate(pdf_filename, pagesize=letter)
    elements = []
    
    # Set up styles for the document
    styles = getSampleStyleSheet()
    title_style = styles['Title']
    normal_style = styles['Normal']
    normal_style.alignment = 4  # Justify the text
    
    # Title
    title = f"Vehicle Damage Report for {vehicle_type} - {brand}"
    elements.append(Paragraph(title, title_style))
    elements.append(Spacer(1, 12))  # Add a space after the title
    
    # Damage Details
    for damage in damage_details:
        damage_text = f"Damage Type: {damage['damage_type']} | Cost: ₹ {damage['cost']}"
        elements.append(Paragraph(damage_text, normal_style))
    
    # Total Cost
    elements.append(Spacer(1, 12))  # Space before total cost
    total_cost_text = f"<b>Total Repair Cost: ₹ {total_cost}</b>"
    elements.append(Paragraph(total_cost_text, normal_style))
    
    # Add Image to the PDF (make sure the image does not overlap with text)
    elements.append(Spacer(1, 24))  # Add space before the image
    
    # Open the image using PIL and check if it's valid
    try:
        pil_image = PILImage.open(image_path)
        pil_image.verify()  # Verify the image integrity
        image = Image(image_path, width=400, height=300)
        elements.append(image)
    except Exception as e:
        print(f"Error opening image: {e}")
    
    # Build the PDF
    doc.build(elements)
    
    return pdf_filename


@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        vehicle_type = request.form.get('vehicle_type')
        brand = request.form.get('vehicle_brand')
        uploaded_file = request.files.get('image_file')

        if not uploaded_file or vehicle_type not in MODEL_PATHS or not brand:
            flash('Invalid vehicle type, brand, or file.', 'danger')
            return render_template('upload.html')

        model = load_yolo_model(vehicle_type)
        

        if not model:
            flash('Failed to load YOLO model.', 'danger')
            return render_template('upload.html')

        # Open the uploaded image file
        image = PILImage.open(uploaded_file.stream)  # Correctly use PIL to open the image
        results = model(image)
        if not results:
            flash('No objects detected in the image.', 'danger')
            return render_template('upload.html')

        result = results[0]
        class_names = result.names
        detected_classes = [int(cls) for cls in result.boxes.cls]
        print("Detected class names:", class_names)
        #
        damage_details = []
        for detected_class in detected_classes:
            damage_detected = class_names[detected_class]
            cost = PARTS_COST.get(vehicle_type, {}).get(brand, {}).get(damage_detected, 0)
            damage_details.append({'damage_type': damage_detected, 'cost': cost})

        total_cost = sum(d['cost'] for d in damage_details)
        print("Detected:", damage_detected)
        print(total_cost)
        image_with_boxes = draw_bounding_boxes(np.array(image), results, class_names)
        image_path = "static/output.jpg"
        cv2.imwrite(image_path, image_with_boxes)

        # Store the prediction result in the database with the user_id
        for damage in damage_details:
            new_record = VehicleDamage(
                vehicle_type=vehicle_type,
                vehicle_brand=brand,
                detected_damage=damage['damage_type'],
                cost=damage['cost'],
                total_cost=total_cost,
                image_path=image_path,
                created_at=datetime.utcnow(),
                user_id=current_user.id  # Store the logged-in user's ID
            )
            db.session.add(new_record)

        # Commit to save all records in the database
        db.session.commit()

        # Generate the PDF
        pdf_path = generate_pdf(vehicle_type, brand, damage_details, total_cost, image_path)

        # Show the results on the webpage
        return render_template(
            'upload.html',
            image_path=image_path,
            repair_cost=total_cost,
            damage_details=damage_details,
            pdf_path=pdf_path  # Pass the PDF path to the template for downloading
        )

    return render_template('upload.html')



from flask_login import login_required
@app.route('/assessment')
@login_required
def assessment():
    results = VehicleDamage.query.filter_by(user_id=current_user.id).all()
    return render_template('assessment.html', results=results)

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

#ADMIN MODULE
@app.route('/admin')
def admin():
    return render_template('admin.html')

@app.route('/view')
def view():
    data = User.query.all()
    return render_template('view.html', data=data)

@app.route('/metrics')
def metrics():
    return render_template('metrics.html')



if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)
