package improve_model;

import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.classifiers.Evaluation;
import implement_model.DecisionTreeJ48;
import implement_model.LogisticRegressionModel;
import implement_model.RandomForestModel;
import implement_model.NaiveBayesModel;

public class DiscretizedExperiment {

        public static void main(String[] args) throws Exception {
                // Load discretized datasets
                Instances trainDisc = DataSource.read("dataset/train_discretized.arff");
                Instances testDisc = DataSource.read("dataset/test_discretized.arff");

                trainDisc.setClassIndex(trainDisc.numAttributes() - 1);
                testDisc.setClassIndex(testDisc.numAttributes() - 1);

                int yes = trainDisc.classAttribute().indexOfValue("Yes");

                Evaluation nb = NaiveBayesModel.runModel(
                        trainDisc, testDisc,
                        "models/experiments/naive_bayes_discretized.model",
                        "results/experiments/NaiveBayes_discretized.csv");

                Evaluation j48 = DecisionTreeJ48.runModel(
                        trainDisc, testDisc,
                        "models/experiments/j48_discretized.model",
                        "results/experiments/J48_discretized.csv");

                Evaluation lr = LogisticRegressionModel.runModel(
                        trainDisc, testDisc,
                        "models/experiments/logistic_discretized.model",
                        "results/experiments/Logistic_discretized.csv");

                Evaluation rf = RandomForestModel.runModel(
                        trainDisc, testDisc,
                        "models/experiments/random_forest_discretized.model",
                        "results/experiments/RandomForest_discretized.csv");

                System.out.println("\n================ SUMMARY (class = Yes) ================");
                System.out.printf("%-15s %8s %9s %8s %8s %8s %8s%n",
                        "Model", "Acc(%)", "Precision", "Recall", "F1", "AUC", "Kappa");
                printRow("NaiveBayes", nb, yes);
                printRow("J48", j48, yes);
                printRow("Logistic", lr, yes);
                printRow("RandomForest", rf, yes);

                System.out.println("All discretized experiments completed!");
        }
        static void printRow(String name, Evaluation e, int yes) {
                System.out.printf("%-15s %8.2f %9.3f %8.3f %8.3f %8.3f %8.3f%n",
                        name, e.pctCorrect(), e.precision(yes), e.recall(yes),
                        e.fMeasure(yes), e.areaUnderROC(yes), e.kappa());
        }
}