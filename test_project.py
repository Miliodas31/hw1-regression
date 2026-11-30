"""Functional checks of inference and real Streamlit execution."""
import pickle
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from inference import prepare_input

ROOT = Path(__file__).resolve().parent
class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT/'artifacts'/'model.pickle','rb') as f: cls.bundle=pickle.load(f)
        cls.sample=pd.read_csv(ROOT/'data'/'example_input.csv')
    def test_raw_and_numeric_inputs_agree(self):
        clean, _=prepare_input(self.sample,self.bundle)
        predictions=self.bundle['model'].predict(clean)
        clean2, _=prepare_input(clean,self.bundle)
        np.testing.assert_allclose(predictions,self.bundle['model'].predict(clean2))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertEqual(predictions.shape,(5,))
    def test_missing_values_and_unknown_category(self):
        frame=self.sample.copy()
        frame.loc[0,'engine']=np.nan
        frame.loc[1,'fuel']='Unknown fuel'
        clean, notes=prepare_input(frame,self.bundle)
        self.assertGreaterEqual(len(notes),2)
        self.assertTrue(np.isfinite(self.bundle['model'].predict(clean)).all())
    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError): prepare_input(self.sample.drop(columns='year'),self.bundle)
        for col, bad in [('year',np.inf),('engine','wrong CC'),('km_driven',-1),('seats',4.5)]:
            frame=self.sample.copy().astype(object);frame.loc[0,col]=bad
            with self.subTest(col=col),self.assertRaises(ValueError): prepare_input(frame,self.bundle)
        with self.assertRaises(ValueError): prepare_input(self.sample.iloc[:0],self.bundle)
    def test_column_order_and_extra_fields(self):
        clean,_=prepare_input(self.sample,self.bundle)
        shuffled=self.sample[list(reversed(self.sample.columns))].copy()
        shuffled['selling_price']=1
        clean2,_=prepare_input(shuffled,self.bundle)
        np.testing.assert_allclose(self.bundle['model'].predict(clean),self.bundle['model'].predict(clean2))
    def test_streamlit_start_and_form(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=40).run()
        self.assertEqual(len(app.exception),0, str(app.exception))
        calculate=[b for b in app.button if b.label=='Рассчитать цену'][0]
        calculate.click().run()
        self.assertEqual(len(app.exception),0,str(app.exception))
        self.assertTrue(any(m.label=='Оценка цены, ед. цены' for m in app.metric))
        app.radio[0].set_value('CSV-файл').run()
        self.assertEqual(len(app.exception),0,str(app.exception))

if __name__=='__main__': unittest.main(verbosity=2)
