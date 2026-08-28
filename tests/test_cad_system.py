import unittest
from src.dataset import generate_cad_dataset
from src.preprocessor import build_preprocessing_pipeline, prepare_train_test_data
from src.models import get_model_zoo
from src.predict import CADPredictor
from src.auth import authenticate_user, create_patient_user, change_user_password
from src.sleep_activity import evaluate_sleep_entry
from src.prescriptions import add_nurse_prescription, get_patient_prescriptions

class TestCardioCareAI(unittest.TestCase):

    def setUp(self):
        self.df = generate_cad_dataset(n_samples=100, random_state=42)

    def test_dataset_generation(self):
        self.assertEqual(len(self.df), 100)
        self.assertIn('cad_diagnosis', self.df.columns)

    def test_preprocessing_pipeline(self):
        X, y = prepare_train_test_data(self.df)
        pipeline = build_preprocessing_pipeline()
        X_trans = pipeline.fit_transform(X)
        self.assertEqual(X_trans.shape[0], 100)

    def test_model_zoo(self):
        zoo = get_model_zoo()
        self.assertIn('Logistic Regression', zoo)

    def test_prediction_engine(self):
        predictor = CADPredictor()
        patient = {
            'age': 62, 'sex': 'Male', 'bmi': 31.0, 'smoking': 1, 'diabetes': 1,
            'family_history': 1, 'resting_bp': 155, 'cholesterol': 270, 'ldl': 175,
            'hdl': 35, 'triglycerides': 230, 'fasting_blood_sugar': 1,
            'chest_pain_type': 'typical_angina', 'resting_ecg': 'st_t_abnormality',
            'max_heart_rate': 120, 'exercise_angina': 1, 'st_depression': 2.5,
            'st_slope': 'flat', 'major_vessels': 2, 'thallium_stress_test': 'reversible_defect',
            'ejection_fraction': 48.0
        }
        res = predictor.predict_patient(patient)
        self.assertIn('cad_probability_pct', res)
        self.assertGreater(res['cad_probability_pct'], 50.0)

    def test_auth_and_patient_creation(self):
        res = create_patient_user('admin', 'test_user_qa', 'TempPass123!', 'Test User QA', 'qa@test.com', '+1-555-9999', 50)
        self.assertTrue(res['success'])
        auth = authenticate_user('test_user_qa', 'TempPass123!')
        self.assertTrue(auth.get('authenticated'))
        self.assertEqual(auth['user']['role'], 'PATIENT')
        pwd_res = change_user_password('test_user_qa', 'TempPass123!', 'NewSecret123!')
        self.assertTrue(pwd_res['success'])

    def test_sleep_under_5h_alert(self):
        eval_res = evaluate_sleep_entry(4.0)
        self.assertTrue(eval_res['is_under_5_hours'])
        self.assertEqual(eval_res['alert_level'], 'CRITICAL_ALERT')

    def test_nurse_prescription_issuance(self):
        rx_res = add_nurse_prescription(
            nurse_username='nurse',
            nurse_name='Nurse Clara Vance, RN',
            patient_username='test_user_qa',
            patient_name='Test User QA',
            medicine_name='Atorvastatin',
            dosage='20 mg',
            timing_morning=False,
            timing_afternoon=False,
            timing_night=True,
            night_time='08:00 PM'
        )
        self.assertTrue(rx_res['success'])
        rxs = get_patient_prescriptions('test_user_qa')
        self.assertGreaterEqual(len(rxs), 1)

if __name__ == '__main__':
    unittest.main()
