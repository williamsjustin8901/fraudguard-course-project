from locust import HttpUser, task, between


class FraudGuardUser(HttpUser):
    wait_time = between(0.5, 2.0)

    def on_start(self):
        self.headers = {"X-API-Key": "bP-y3qWKxG5WK4fLF2gK5C_jACUFfQSusc-p3QTkTWs"}
        self.payload = {
            "amount": 2667.70,
            "oldbalanceOrg": 18983.07,
            "newbalanceOrig": 0.0,
            "oldbalanceDest": 5474.90,
            "newbalanceDest": 8142.60,
        }

    @task
    def predict(self):
        self.client.post("/predict", json=self.payload, headers=self.headers)
