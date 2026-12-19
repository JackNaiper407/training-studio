from studio.runner.tracking import MlflowTracker, mlflow_name


def test_mlflow_names_drop_characters_mlflow_refuses():
    assert mlflow_name("test_F1 (macro)") == "test_F1_macro"
    assert mlflow_name("test_recall_no smoking/person") == "test_recall_no_smoking_person"
    assert mlflow_name("eval_loss") == "eval_loss"
    assert mlflow_name("()") == "metric"


def test_mlflow_error_is_a_warning_not_a_failure(capsys):
    class Broken:
        def log_metrics(self, *a, **k):
            raise RuntimeError("server down")

    t = MlflowTracker.__new__(MlflowTracker)
    t.mlflow = Broken()
    t.log_metrics({"loss": 1.0}, step=1)
    assert "server down" in capsys.readouterr().err
