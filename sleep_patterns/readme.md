Project Title:
Academic Performance Prediction System Using Machine Learning

Steps to Run:
1. Install requirements
   pip install -r requirements.txt

2. Run application
   python app.py

3. Open browser
   http://127.0.0.1:5000

Technology Used:
- Python
- Flask
- Scikit-Learn
- Random Forest Regressor
- HTML/CSS/JavaScriptProject Title:
Academic Performance Prediction System Using Machine Learning


## Predict Function

The prediction starts when the user clicks the Predict Score button.

```html
<button id="predict-btn" onclick="predict()">
    Predict Score
</button>
```

This calls the JavaScript function:

```javascript
async function predict() {
    const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    });

    const data = await response.json();
    renderResult(data);
}
```

The prediction request is then handled by Flask:

```python
@app.route("/api/predict", methods=["POST"])
def api_predict():
```

## Predict Again Function

After the first prediction, the button text changes automatically:

```javascript
label.textContent = 'Predict again';
```

When the user clicks the button again, the same `predict()` function is called with the updated inputs and a new prediction is generated.

## Workflow

User enters details → Clicks Predict Score → `predict()` function sends data to Flask API → `api_predict()` processes the data and generates prediction → Results are displayed on the webpage.
