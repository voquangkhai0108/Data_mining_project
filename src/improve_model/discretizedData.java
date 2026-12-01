package improve_model;

import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Discretize;
import weka.core.converters.ConverterUtils.DataSource;
import weka.core.converters.ConverterUtils.DataSink;
import weka.filters.supervised.instance.Resample;
import weka.core.converters.CSVSaver;
import java.io.File;

public class discretizedData {
    public static void main(String[] args) throws Exception {
        Instances trainData = DataSource.read("dataset/train.arff");
        Instances testData = DataSource.read("dataset/test.arff");
        // Set class attribute
        trainData.setClassIndex(trainData.numAttributes() - 1);
        testData.setClassIndex(testData.numAttributes() - 1);

        // Equal-frequency discretization with 5 bins
        Instances[] result = discretizeData(trainData, testData, true, 5);

        Instances trainDisc = result[0];
        Instances testDisc = result[1];

        // Export transformed datasets
        DataSink.write("dataset/train_discretized.arff", trainDisc);
        DataSink.write("dataset/test_discretized.arff", testDisc);

        // To CSV
        CSVSaver csvSaver = new CSVSaver();

        csvSaver.setInstances(testDisc);
        csvSaver.setFile(new File("dataset/test_discretized.csv"));
        csvSaver.writeBatch();

        System.out.println("Discretization completed!");
        System.out.println("Train instances: " + trainDisc.numInstances());
        System.out.println("Test instances: " + testDisc.numInstances());
    }
    static Instances[] discretizeData(Instances trainData, Instances testData, boolean equalFrequency, int bins) throws Exception {
        Discretize discretize = new Discretize();
        // Apply only to 9 numeric attributes
        discretize.setAttributeIndices("1-9");

        // Number of bins
        discretize.setBins(bins);

        // true = Equal-frequency
        // false = Equal-width
        discretize.setUseEqualFrequency(equalFrequency);

        // Learn cut points from training data
        discretize.setInputFormat(trainData);
        Instances trainDisc = Filter.useFilter(trainData, discretize);

        // Apply the same cut points to test data
        Instances testDisc = Filter.useFilter(testData, discretize);
        return new Instances[]{trainDisc, testDisc};
    }
}
