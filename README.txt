Thyroid cancer recurrence project - files
  Thyroid_Recurrence_Project_Documentation.docx  the document to submit (fill name, Colab link, screenshots)
  Thyroid_Diff.csv                               dataset (UCI 915)
  analysis.py / thyroid_recurrence.ipynb         full analysis; notebook is for Google Colab
  deploy/                                        copy this folder to EC2 (app.py, model.joblib, model_stack.joblib, model_meta.json, requirements.txt)
  fig/                                           all charts (it* = IT team, bz* = business owner)
  thyroid_api.postman_collection.json            import into Postman, set base_url to http://<EC2_PUBLIC_IP>:5000

Run locally:  pip install pandas numpy scipy scikit-learn matplotlib pillow joblib flask
              python analysis.py                  (2-3 minutes)
              cd deploy && python app.py          then POST to http://127.0.0.1:5000/predict
