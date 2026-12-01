package improve_model;

import weka.clusterers.SimpleKMeans;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.core.converters.ConverterUtils.DataSink;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.AddCluster;
import weka.filters.unsupervised.attribute.Reorder;

public class clusterData {

    public static void main(String[] args) throws Exception {
        int k = 3;  // num clusters

        Instances train = DataSource.read("dataset/train.arff");
        Instances test  = DataSource.read("dataset/test.arff");

        // add cluster column to train and test
        AddCluster addCluster = makeAddCluster(train, k);
        Instances trainC = Filter.useFilter(train, addCluster);
        Instances testC  = Filter.useFilter(test, addCluster);

        // Reorder columns so that the cluster column is before the class label
        Reorder reorder = makeReorder(trainC);
        Instances trainFinal = Filter.useFilter(trainC, reorder);
        Instances testFinal  = Filter.useFilter(testC, reorder);

        trainFinal.setClassIndex(trainFinal.numAttributes() - 1);
        testFinal.setClassIndex(testFinal.numAttributes() - 1);

        printClusterStats(trainFinal, k);
        DataSink.write("dataset/train_cluster.arff", trainFinal);
        DataSink.write("dataset/test_cluster.arff", testFinal);
        System.out.println("Saved train_cluster.arff and test_cluster.arff");
    }

    // Create AddCluster filter with k clusters, using the training data to learn the cluster centroids
    static AddCluster makeAddCluster(Instances train, int k) throws Exception {
        SimpleKMeans kmeans = new SimpleKMeans();
        kmeans.setNumClusters(k);
        kmeans.setSeed(10);

        AddCluster addCluster = new AddCluster();
        addCluster.setClusterer(kmeans);
        addCluster.setIgnoredAttributeIndices("last");  // Ignore the class label when clustering
        addCluster.setInputFormat(train);
        return addCluster;
    }

    // After clustering, reorder the attributes so that the cluster column is before the class label
    // This function reorders the columns to: features..., CLUSTER, CLASS
    static Reorder makeReorder(Instances data) throws Exception {
        int n = data.numAttributes();
        int clusterCol = n;       // the last column is currently the cluster
        int classCol = n - 1;     // the second-to-last column is currently the class
        int lastFeature = n - 2;  // features are usually indices 1..n-2

        Reorder reorder = new Reorder();
        reorder.setAttributeIndices("1-" + lastFeature + "," + clusterCol + "," + classCol);
        reorder.setInputFormat(data);
        return reorder;
    }

    // Print statistics for each cluster
    static void printClusterStats(Instances data, int k) {
        int clusterCol = data.numAttributes() - 2;
        int yesIndex = data.classAttribute().indexOfValue("Yes");

        int[] size = new int[k];
        int[] yes = new int[k];

        for (int i = 0; i < data.numInstances(); i++) {
            int c = (int) data.instance(i).value(clusterCol);
            size[c]++;
            if ((int) data.instance(i).classValue() == yesIndex) {
                yes[c]++;
            }
        }

        System.out.println("Cluster   Size   Yes   Rate");
        for (int c = 0; c < k; c++) {
            double rate = size[c] == 0 ? 0 : 100.0 * yes[c] / size[c];
            System.out.printf("%-7d %-6d %-5d %.2f%%%n", c, size[c], yes[c], rate);
        }
    }
}