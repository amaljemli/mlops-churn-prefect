"""
deploiement_prefect.py
Déploiement et planification quotidienne des flows Prefect (Étape 05).

Utilisation (3 terminaux) :
    Terminal 1 : prefect server start --host 0.0.0.0
    Terminal 2 : prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
                 python deploiement_prefect.py
    Terminal 3 : prefect deployment ls
                 prefect deployment run 'all/ml-pipeline-all'
                 prefect deployment run 'train/ml-pipeline-train'
"""

from prefect import serve

from pipeline_prefect import all_flow, clean, code, evaluate, install, predict, train

if __name__ == "__main__":
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        cron="0 2 * * *",
        tags=["full-pipeline", "mlops"],
        description="Exécution complète quotidienne du pipeline MLOps à 02:00",
    )
    train_deployment = train.to_deployment(
        name="ml-pipeline-train",
        cron="0 3 * * *",
        tags=["training", "mlops"],
        description="Entraînement quotidien du modèle de churn",
    )
    evaluate_deployment = evaluate.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["evaluation", "mlops"],
        description="Évaluation du modèle sauvegardé",
    )
    predict_deployment = predict.to_deployment(
        name="ml-pipeline-predict",
        tags=["prediction", "mlops"],
        description="Prédiction sur un exemple client",
    )
    code_deployment = code.to_deployment(
        name="ml-pipeline-code",
        tags=["quality", "mlops"],
        description="Formatage, qualité, sécurité et tests unitaires",
    )
    install_deployment = install.to_deployment(
        name="ml-pipeline-install",
        tags=["mlops", "setup"],
        description="Installation des dépendances Python",
    )
    clean_deployment = clean.to_deployment(
        name="ml-pipeline-clean",
        tags=["maintenance", "mlops"],
        description="Nettoyage des fichiers temporaires et caches",
    )

    serve(
        all_deployment,
        train_deployment,
        evaluate_deployment,
        predict_deployment,
        code_deployment,
        install_deployment,
        clean_deployment,
    )
