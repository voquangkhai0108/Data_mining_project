package model_evaluation;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.util.Random;

import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;

import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.meta.FilteredClassifier;

import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.trees.J48;
import weka.classifiers.functions.Logistic;
import weka.classifiers.trees.RandomForest;

import weka.clusterers.SimpleKMeans;

import weka.filters.Filter;
import weka.filters.MultiFilter;

import weka.filters.unsupervised.attribute.Discretize;
import weka.filters.unsupervised.attribute.AddCluster;
import weka.filters.unsupervised.attribute.Reorder;

import weka.filters.supervised.instance.SMOTE;

public class ModelEvaluation {
    private static final String DATA_PATH = "dataset/train.arff";
    private static final String RESULT_PATH =
            "results/model_evaluation.csv";

    private static final int FOLDS = 10;
    private static final int SEED = 42;

    public static void main(String[] args) throws Exception {
        // Load training dataset
        Instances data = DataSource.read(DATA_PATH);

        if (data == null || data.numInstances() == 0) {
            throw new Exception("Dataset is empty or cannot be loaded.");
        }

        // Set the last attribute as the class label
        data.setClassIndex(data.numAttributes() - 1);

        if (!data.classAttribute().isNominal()) {
            throw new Exception("The class attribute must be nominal.");
        }

        int yesIndex = data.classAttribute().indexOfValue("Yes");

        if (yesIndex < 0) {
            throw new Exception("Class value 'Yes' was not found.");
        }

        int yesCount = 0;
        int noCount = 0;

        for (int i = 0; i < data.numInstances(); i++) {
            String label = data.instance(i).stringValue(data.classIndex());

            if (label.equals("Yes")) {
                yesCount++;
            } else if (label.equals("No")) {
                noCount++;
            }
        }

        System.out.println("\nClass Distribution:");
        System.out.println("Yes: " + yesCount);
        System.out.println("No: " + noCount);
        System.out.printf("Yes ratio: %.2f%%%n", 100.0 * yesCount / data.numInstances());

        System.out.println("Dataset loaded successfully.");
        System.out.println("Instances: " + data.numInstances());
        System.out.println("Attributes: " + data.numAttributes());
        System.out.println("Class: " + data.classAttribute().name());
        System.out.println("Cross-validation: " + FOLDS + "-fold");

        // Create result directory
        File resultFile = new File(RESULT_PATH);
        File parent = resultFile.getParentFile();

        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }

        // Run experiments
        String[] techniques = {
            "Original",
            "Discretization",
            "Clustering",
            "SMOTE"
        };

        String[] models = {
            "NaiveBayes",
            "J48",
            "Logistic",
            "RandomForest"
        };

        try (BufferedWriter writer =
                new BufferedWriter(new FileWriter(resultFile))) {

            writer.write(
                "Technique,Model,Accuracy,Precision_Yes,Recall_Yes,"
                + "F1_Yes,AUC_Yes,Kappa,Training_Time_ms,"
                + "Prediction_Time_ms"
            );
            writer.newLine();

            for (String technique : techniques) {
                for (String modelName : models) {
                    System.out.println(
                        "\n========================================"
                    );
                    System.out.println(
                        "Technique: " + technique
                        + " | Model: " + modelName
                    );

                    EvaluationResult result = evaluate(data, technique, modelName, yesIndex);

                    printResult(modelName, technique, result);

                    writeResult(writer, technique, modelName, result);
                }
            }
        }

        System.out.println("\nAll experiments completed.");
        System.out.println("Results saved to: " + RESULT_PATH);
    }

    // ---RUN STRATIFIED 10-FOLD CROSS-VALIDATION---
    private static EvaluationResult evaluate(
            Instances originalData,
            String technique,
            String modelName,
            int yesIndex) throws Exception {

        Instances data = new Instances(originalData);

        Random random = new Random(SEED);

        // Randomize and stratify the dataset
        data.randomize(random);
        data.stratify(FOLDS);

        Evaluation evaluation = new Evaluation(data);

        long totalTrainingTime = 0;
        long totalPredictionTime = 0;

        for (int fold = 0; fold < FOLDS; fold++) {
            // Split into training and validation folds
            Instances train = data.trainCV(FOLDS, fold, random);
            Instances test = data.testCV(FOLDS, fold);

            train.setClassIndex(train.numAttributes() - 1);
            test.setClassIndex(test.numAttributes() - 1);

            // Create a fresh classifier and filter for each fold
            Classifier classifier = createClassifier(
                modelName, technique, train
            );

            // Train the model
            long startTrain = System.nanoTime();
            classifier.buildClassifier(train);

            long endTrain = System.nanoTime();
            totalTrainingTime += endTrain - startTrain;

            // Measure prediction time
            long startPredict = System.nanoTime();

            for (int i = 0; i < test.numInstances(); i++) {
                classifier.distributionForInstance(test.instance(i));
            }

            long endPredict = System.nanoTime();

            totalPredictionTime += endPredict - startPredict;

            // Accumulate evaluation results across folds
            evaluation.evaluateModel(classifier, test);

            System.out.println(
                "Fold " + (fold + 1) + "/" + FOLDS + " completed."
            );
        }

        System.out.println("\nConfusion Matrix:");
        System.out.println(evaluation.toMatrixString());

        System.out.println("\nClass Details:");
        System.out.println(evaluation.toClassDetailsString());

        EvaluationResult result = new EvaluationResult();

        result.accuracy = evaluation.pctCorrect();
        result.precision = evaluation.precision(yesIndex);
        result.recall = evaluation.recall(yesIndex);
        result.f1 = evaluation.fMeasure(yesIndex);
        result.auc = evaluation.areaUnderROC(yesIndex);
        result.kappa = evaluation.kappa();

        result.trainingTime = totalTrainingTime / 1_000_000.0;

        result.predictionTime = totalPredictionTime / 1_000_000.0;

        return result;
    }

    // ---CREATE CLASSIFIER AND APPLY IMPROVEMENT TECHNIQUE---
    private static Classifier createClassifier(
            String modelName,
            String technique,
            Instances train) throws Exception {

        Classifier baseModel;

        // Select classification algorithm
        switch (modelName) {
            case "NaiveBayes":
                baseModel = new NaiveBayes();
                break;

            case "J48":
                baseModel = new J48();
                break;

            case "Logistic":
                baseModel = new Logistic();
                break;

            case "RandomForest":
                RandomForest rf = new RandomForest();
                rf.setNumIterations(100);
                rf.setSeed(SEED);
                baseModel = rf;
                break;

            default:
                throw new Exception(
                    "Unknown model: " + modelName
                );
        }

        // Original model: no additional filter
        if (technique.equals("Original")) {
            return baseModel;
        }

        // Other techniques are fitted inside each training fold
        Filter filter = createFilter(technique, train);

        FilteredClassifier filteredModel =
                new FilteredClassifier();

        filteredModel.setFilter(filter);
        filteredModel.setClassifier(baseModel);

        return filteredModel;
    }

    // ---CREATE FILTER FOR IMPROVEMENT TECHNIQUE---
    private static Filter createFilter(
            String technique,
            Instances train) throws Exception {

        switch (technique) {
            case "Discretization":
                Discretize discretize = new Discretize();

                // Apply to the first 9 numerical attributes
                discretize.setAttributeIndices("1-9");
                discretize.setBins(5);
                discretize.setUseEqualFrequency(true);

                return discretize;

            case "Clustering":
                int numberOfAttributes =
                        train.numAttributes();

                // AddCluster learns K-Means using training data
                SimpleKMeans kmeans = new SimpleKMeans();
                kmeans.setNumClusters(3);
                kmeans.setSeed(10);

                AddCluster addCluster = new AddCluster();
                addCluster.setClusterer(kmeans);

                // Do not use the class label for clustering
                addCluster.setIgnoredAttributeIndices("last");

                // Reorder attributes:
                // features, cluster, class
                Reorder reorder = new Reorder();

                reorder.setAttributeIndices(
                    "1-" + (numberOfAttributes - 1)
                    + "," + (numberOfAttributes + 1)
                    + "," + numberOfAttributes
                );

                MultiFilter clusterPipeline = new MultiFilter();
                clusterPipeline.setFilters(
                    new Filter[] { addCluster, reorder }
                );
                return clusterPipeline;

            case "SMOTE":
                SMOTE smote = new SMOTE();

                smote.setPercentage(300.0);
                smote.setNearestNeighbors(5);

                return smote;

            default:
                throw new Exception(
                    "Unknown technique: " + technique
                );
        }
    }

    // ---PRINT EVALUATION RESULTS---
    private static void printResult(
            String modelName,
            String technique,
            EvaluationResult r) {

        System.out.println("\nTechnique: " + technique);
        System.out.println("Model: " + modelName);

        System.out.printf("Accuracy: %.2f%%%n", r.accuracy);
        System.out.printf("Precision (Yes): %.4f%n", r.precision);
        System.out.printf("Recall (Yes): %.4f%n", r.recall);
        System.out.printf("F1-score (Yes): %.4f%n", r.f1);
        System.out.printf("AUC (Yes): %.4f%n", r.auc);
        System.out.printf("Kappa: %.4f%n", r.kappa);

        System.out.printf(
            "Total training time: %.3f ms%n",
            r.trainingTime
        );

        System.out.printf(
            "Total prediction time: %.3f ms%n",
            r.predictionTime
        );
    }

    // ---EXPORT RESULTS TO CSV---
    private static void writeResult(
            BufferedWriter writer,
            String technique,
            String modelName,
            EvaluationResult r) throws Exception {

        writer.write(String.format(
            "%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f",
            technique,
            modelName,
            r.accuracy,
            r.precision,
            r.recall,
            r.f1,
            r.auc,
            r.kappa,
            r.trainingTime,
            r.predictionTime
        ));
        writer.newLine();
        writer.flush();
    }

    // ---STORE EVALUATION METRICS---
    private static class EvaluationResult {
        double accuracy;
        double precision;
        double recall;
        double f1;
        double auc;
        double kappa;

        double trainingTime;
        double predictionTime;
    }
}
