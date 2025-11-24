import numpy as np
from matplotlib import pyplot as plt
import scipy.stats as stats
from scipy.stats import ttest_rel, wilcoxon

from utils import Utils
import pandas as pd
import seaborn as sns
import matplotlib.patches as mpatches
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import ks_2samp
from scipy.stats import mannwhitneyu
from scipy.stats import skew, kurtosis

plt.rcParams.update({'font.size': 24})

class AnalysisRandom:

    def __init__(self):

        '''
        df = utils.load_csv_data_to_df('scholars_data_clean_with_age.csv')
        df = df.dropna(subset=['scholar_name'])

        df_peers=utils.load_csv_data_to_df('sample_scholars_and_peers_data_clean.csv')
        df_peers = df_peers.dropna(subset=['scholar_name'])
        df_combined = pd.concat([df, df_peers], ignore_index=True)
        df_combined = df_combined.dropna(subset=['scholar_name'])
        df_combined=  df_combined.drop_duplicates(subset=['id'])
        df_combined['institute'].replace('', np.nan, inplace=True)

        df_combined=df_combined.dropna(subset=['institute'])


        df_combined['works_count'] = pd.to_numeric(df_combined['works_count'], errors='coerce').fillna(0).astype(int)
        df_combined['cited_by_count'] = pd.to_numeric(df_combined['cited_by_count'], errors='coerce').fillna(0).astype(int)
        df_combined['h-index'] = pd.to_numeric(df_combined['h-index'], errors='coerce').fillna(0).astype(int)

        df_combined = df_combined.loc[df_combined['works_count'] > 0]
        self.df=df_combined
        '''
        print("hi")

    def gen_random_for_sample(self):
        scholars_df = utils.load_csv_data_to_df('sample_with_claude.csv')
        scholars_df.drop(columns=['peer1_count', 'peer2_count', 'peer3_count', 'peer4_count', 'peer5_count', 'peer6_count', 'peer7_count', 'peer8_count', 'peer9_count', 'peer10_count'])
        scholars_df['peer1_id'] = 0
        scholars_df['peer2'] = ''
        scholars_df['peer2_id'] = 0
        scholars_df['peer3'] = ''
        scholars_df['peer3_id'] = 0
        scholars_df['peer4'] = ''
        scholars_df['peer4_id'] = 0
        scholars_df['peer5'] = ''
        scholars_df['peer5_id'] = 0
        scholars_df['peer6'] = ''
        scholars_df['peer6_id'] = 0
        scholars_df['peer7'] = ''
        scholars_df['peer7_id'] = 0
        scholars_df['peer8'] = ''
        scholars_df['peer8_id'] = 0
        scholars_df['peer9'] = ''
        scholars_df['peer9_id'] = 0
        scholars_df['peer10'] = 0
        scholars_df['peer10_id'] = 0
        scholars_count = 0
        for row in scholars_df.iterrows():

            scholars_count += 1
            if scholars_count % 50 == 0:
                utils.write_to_csv(scholars_df, 'sample_with_random.csv')
            scholar_name = row[1]['scholar_name'].replace('\"', '').strip()
            scholar_id = row[1]['id'].replace('\"', '').strip()

            affiliation = row[1]['institute'].replace('\"', '').strip()
            peers_dict = dict()
            print(scholar_name)
            done = False
            while not done:
                print('getting peers')
                benchmark_peers = self.df['id'].sample(n=10)
                print(benchmark_peers)
                for peer_id in benchmark_peers:
                    peer_data=self.df.loc[self.df['id']==peer_id]
                    peer=peer_data['scholar_name'].values[0]
                    if peer==scholar_name:
                        continue
                    if not peer in peers_dict.keys():
                        peer_name = peer.split('-')[0].strip()
                        peer_last_name = peer_name
                        peer_name_parts = peer_name.split(' ')
                        if len(peer_name_parts) > 1:
                            peer_last_name = peer_name_parts[1]
                        peers_dict[peer] = peer_id

                done=True
            # print(peers_dict)
            count = 1
            for k, v in peers_dict.items():
                if count == 11:
                    break
                scholars_df.loc[scholars_df['scholar_name'] == scholar_name, 'peer' + str(count)] = k
                scholars_df.loc[scholars_df['scholar_name'] == scholar_name, 'peer' + str(count) + "_id"] = v
                count += 1
            # pd.set_option('display.max_columns', None)
            # print(scholars_df)
        utils.write_to_csv(scholars_df, 'sample_with_random.csv')


    def create_random_with_peers_df(self):
        sample_df = utils.load_csv_data_to_df('sample_with_random.csv')
        peer_columns = ['id','peer1_id', 'peer2_id', 'peer3_id', 'peer4_id','peer5_id','peer6_id','peer7_id','peer8_id','peer9_id','peer10_id']  # extend this list as needed
        df_ids = sample_df[peer_columns].copy()

        # Flatten the IDs into a single array and extract unique values.
        all_ids = pd.unique(df_ids.values.ravel())

        # Remove any NaN values (if present)
        all_ids = [id_ for id_ in all_ids if pd.notnull(id_)]

        # Now, filter df_all to only include rows with an id in all_ids.
        df_scholars_and_peers = self.df[self.df["id"].isin(all_ids)].copy()

        pd.set_option('display.max_columns', None)

        print(df_scholars_and_peers.head())

        utils.write_to_csv(df_scholars_and_peers, 'random_sample_scholars_and_peers_data_clean.csv')

    def descriptive_stats_all(self):
        total_scholars = self.df.shape[0]

        # Number of different institutes and counts per institute
        num_institutes = self.df['institute'].nunique()
        scholars_per_institute = self.df['institute'].value_counts()
        avg_scholars_per_inst=total_scholars/num_institutes

        # Number of different countries and counts per country
        num_countries = self.df['country_name'].nunique()
        scholars_per_country = self.df['country_name'].value_counts()
        avg_scholars_per_country=total_scholars/num_countries


        # Counts per gender
        scholars_per_gender = self.df['Gender'].value_counts()

        # Print results
        print("Total number of scholars:", total_scholars)
        print("Number of different institutes:", num_institutes)
        print('avg number of scholars per inst {}'.format(avg_scholars_per_inst))
        print("Scholars per institute:")
        print(scholars_per_institute.head(10))
        print("Number of different countries:", num_countries)
        print('avg number of scholars per country {}'.format(avg_scholars_per_country))

        print("Scholars per country:")
        print(scholars_per_country.head(10))
        print("Scholars per gender:")
        print(scholars_per_gender)

        mean_values = self.df[['h-index', 'works_count', 'cited_by_count']].mean()
        std_values = self.df[['h-index', 'works_count', 'cited_by_count']].std()
        median_values = self.df[['h-index', 'works_count', 'cited_by_count']].median()
        mean_age=self.df[['academic_age']].mean()
        std_age=self.df[['academic_age']].std()
        median_age=self.df[['academic_age']].median()


        print("Mean values:")
        print(mean_values)
        print(mean_age)

        print("\nStandard Deviation values:")
        print(std_values)
        print(std_age)

        print("\nMedian values:")
        print(median_values)
        print(median_age)

    def collab_network_analysis(self):
        collab_df=utils.load_csv_data_to_df('scholars_df_random_collab_distance.csv')
        collab_df['average'] = pd.to_numeric(collab_df['average'], errors='coerce').fillna(0).astype(float)
        collab_df['minimum'] = pd.to_numeric(collab_df['minimum'], errors='coerce').fillna(0).astype(float)
        collab_df['maximum'] = pd.to_numeric(collab_df['maximum'], errors='coerce').fillna(0).astype(float)
        collab_df['count'] = pd.to_numeric(collab_df['count'], errors='coerce').fillna(0).astype(float)

        # collab_df['average_5'] = pd.to_numeric(collab_df['average_5'], errors='coerce').fillna(0).astype(float)
        # collab_df['minimum_5'] = pd.to_numeric(collab_df['minimum_5'], errors='coerce').fillna(0).astype(float)
        # collab_df['maximum_5'] = pd.to_numeric(collab_df['maximum_5'], errors='coerce').fillna(0).astype(float)
        # collab_df['count_5'] = pd.to_numeric(collab_df['count_5'], errors='coerce').fillna(0).astype(float)

        # Compute descriptive statistics for all columns
        selected_columns = ['count', 'minimum', 'maximum', 'average']
        desc_stats = collab_df[selected_columns].describe()
        print("Descriptive Statistics:")
        print(desc_stats)

        # Define the threshold value for the average
        threshold = 15

        nonzero_df = collab_df[collab_df['average'] > 0]

        desc_stats = nonzero_df[selected_columns].describe()
        print("Descriptive Statistics:")
        print(desc_stats)

        # Further filter rows where 'avg' is less than the threshold
        filtered_df = nonzero_df[nonzero_df['average'] <= threshold]

        # Calculate percentage relative to the non-zero rows
        if len(nonzero_df) > 0:
            percentage = (len(filtered_df) / len(nonzero_df)) * 100
            print(f"{percentage:.2f}% of rows with non-zero 'average' values have an 'average' less than or equals to {threshold}.")
        else:
            print("No rows with non-zero 'average' values found.")

        # Plotting the distribution of the 'avg' column
        plt.figure(figsize=(10, 6))
        sns.histplot(nonzero_df['average'], bins=20, kde=True, color='blue', edgecolor='black', stat='percent')
        # plt.title("Distribution of Average Collaboration Distance")
        plt.xlabel("Average Collaboration Distance")
        plt.ylabel("Percentage of Scholars")
        plt.tight_layout()

        # Save the figure as a PDF
        plt.savefig(utils.path + "/random_average_collab_distance_dist.jpg")

        plt.show()

    def institute_analysis_overall(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_model.csv')
        df_peers=utils.load_csv_data_to_df('model_sample_scholars_and_peers_data_clean.csv')
        # Example scholars DataFrame

        # Rename the peers institution column for clarity in the merge
        df_peers = df_peers.rename(columns={'id':'peer_id','institute': 'peer_institute'})

        # Specify the peer columns (adjust if you have a different naming convention)
        peer_columns = ['peer1', 'peer2', 'peer3', 'peer4','peer5','peer6','peer7','peer8','peer9','peer10']  # extend this list as needed

        # for col in peer_columns:
        #     df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Melt the scholars DataFrame so that each row corresponds to one peer for a scholar
        df_long = df_scholars.melt(id_vars=['id', 'institute'],
                                   value_vars=peer_columns,
                                   var_name='peer_number',
                                   value_name='peer_id')

        # Drop rows where no peer is provided
        df_long = df_long.dropna(subset=['peer_id'])

        # Merge with the peers DataFrame to get each peer's institution
        df_merged = pd.merge(df_long, df_peers, on='peer_id', how='left')

        # Compare scholar institution with peer institution
        df_merged['same_institution'] = (df_merged['institute'] == df_merged['peer_institute']).astype(int)

        # Group by scholar and sum the matches to count how many peers share the same institution
        result = df_merged.groupby('id')['same_institution'].sum().reset_index()
        result = result.rename(columns={'same_institution': 'num_peers_same_institution'})
        val=result.groupby('num_peers_same_institution').count()*100/len(result)
        # val=val[1:9]
        print(result)
        print(val)
        print(val['id'].sum())
        plt.figure(figsize=(10, 6))
        sns.barplot(data=val, x='num_peers_same_institution', y='id', color='purple')
        # plt.title('Distribution of Number of Peers from the Same Institute Relative to Total Number of Scholars ')
        plt.xlabel('Number of Peers from the Same Institute as Scholar')
        plt.ylabel('Percentage of Scholars')
        plt.tight_layout()
        plt.savefig(utils.path + "/model_num_peers_same_institute_distribution.pdf")

        plt.show()

    def institute_analysis_claude(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_claude.csv')
        df_scholars['institute']=df_scholars['institute'].str.strip().str.lower()
        peer_columns = ['peer1', 'peer2', 'peer3', 'peer4','peer5','peer6','peer7','peer8','peer9','peer10']  # extend this list as needed
        peer_inst_columns = ['peer1_institute', 'peer2_institute', 'peer3_institute', 'peer4_institute','peer5_institute','peer6_institute','peer7_institute','peer8_institute','peer9_institute','peer10_institute']  # extend this list as needed

        for i in range(len(peer_columns)):
            col=peer_columns[i]
            inst_col=peer_inst_columns[i]
            df_scholars[inst_col] = df_scholars[col].str.split(';').str[1].str.strip().str.lower()
            df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Initialize a new column to count matches
        df_scholars['peers_same_institution'] = 0

        # For each peer_institute column, compare with the scholar's institution and sum the matches.
        for col in peer_inst_columns:
            # If the peer institution equals the scholar's institution, count 1; missing values will be treated as non-matches.
            df_scholars['peers_same_institution'] += (df_scholars['institute'] == df_scholars[col]).astype(int)

        print(df_scholars[['scholar_name', 'institute', 'peers_same_institution']])
        val=df_scholars.groupby('peers_same_institution').count()
        print(val['scholar_name'])


    def country_analysis(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_model_test.csv')
        df_peers = utils.load_csv_data_to_df('model_sample_scholars_and_peers_data_clean_test.csv')
        # Example scholars DataFrame

        # Rename the peers institution column for clarity in the merge
        df_peers = df_peers.rename(columns={'id': 'peer', 'country_name': 'peer_country_name'})

        # Specify the peer columns (adjust if you have a different naming convention)
        peer_columns = ['peer1', 'peer2', 'peer3', 'peer4', 'peer5', 'peer6', 'peer7', 'peer8', 'peer9',
                        'peer10']  # extend this list as needed

        # for col in peer_columns:
        #     df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Melt the scholars DataFrame so that each row corresponds to one peer for a scholar
        df_long = df_scholars.melt(id_vars=['id', 'country_name'],
                                   value_vars=peer_columns,
                                   var_name='peer_number',
                                   value_name='peer')

        # Drop rows where no peer is provided
        df_long = df_long.dropna(subset=['peer'])
        df_long=df_long[df_long['peer'].str.strip().astype(bool)]
        # Merge with the peers DataFrame to get each peer's institution
        df_merged = pd.merge(df_long, df_peers, on='peer', how='left')

        # Compare scholar institution with peer institution
        df_merged['same_country'] = (df_merged['country_name'] == df_merged['peer_country_name']).astype(int)

        # Group by scholar and sum the matches to count how many peers share the same institution
        result = df_merged.groupby('id')['same_country'].sum().reset_index()
        result = result.rename(columns={'same_country': 'num_peers_same_country'})
        val = result.groupby('num_peers_same_country').count()*100/len(result)
        print(result)
        print(val)
        print(val['id'].sum())
        plt.figure(figsize=(10, 6))
        sns.barplot(data=val, x='num_peers_same_country', y='id', color='blue')
        # plt.title('Distribution of Number of Peers from the Same Country Relative to Total Number of Scholars')
        plt.xlabel('Number of Peers from the Same Country as Scholar')
        plt.ylabel('Percentage of Scholars')
        plt.tight_layout()

        # Optionally, save the figure as a PDF
        plt.savefig(utils.path + "/model_num_peers_same_country_distribution.pdf")

        plt.show()

    def gender_analysis(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_model.csv')
        df_peers = utils.load_csv_data_to_df('model_sample_scholars_and_peers_data_clean.csv')

        df_scholars=df_scholars.loc[df_scholars['Gender']!='N']
        # Example scholars DataFrame

        # Rename the peers institution column for clarity in the merge
        df_peers = df_peers.rename(columns={'id': 'peer_id', 'Gender': 'peer_Gender'})

        # Specify the peer columns (adjust if you have a different naming convention)
        peer_columns = ['peer1', 'peer2', 'peer3', 'peer4', 'peer5', 'peer6', 'peer7', 'peer8', 'peer9',
                        'peer10']  # extend this list as needed

        # for col in peer_columns:
        #     df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Melt the scholars DataFrame so that each row corresponds to one peer for a scholar
        df_long = df_scholars.melt(id_vars=['id', 'Gender'],
                                   value_vars=peer_columns,
                                   var_name='peer_number',
                                   value_name='peer_id')

        # Drop rows where no peer is provided
        df_long = df_long.dropna(subset=['peer_id'])
        df_long = df_long[df_long['peer_id'].str.strip().astype(bool)]
        # Merge with the peers DataFrame to get each peer's institution
        df_merged = pd.merge(df_long, df_peers, on='peer_id', how='left')
        df_merged = df_merged.dropna(subset=['peer_Gender'])
        df_merged=df_merged.loc[df_merged['peer_Gender']!='N']

        # Compare scholar institution with peer institution
        df_merged['same_gender'] = (df_merged['Gender'] == df_merged['peer_Gender']).astype(int)

        # Group by scholar and sum the matches to count how many peers share the same institution
        result = df_merged.groupby('id')['same_gender'].mean().reset_index()
        result = result.rename(columns={'same_gender': 'ratio_peers_same_gender'})
        val = result.groupby('ratio_peers_same_gender').count()
        print(result)
        print(val)
        print(val['id'].sum())

        df_male=df_merged.loc[df_merged['Gender']=='M']
        df_male['same_gender'] = (df_male['Gender'] == df_male['peer_Gender']).astype(int)
        result_male = df_male.groupby('id')['same_gender'].mean().reset_index()
        result_male = result_male.rename(columns={'same_gender': 'ratio_peers_same_gender'})
        val_male = result_male.groupby('ratio_peers_same_gender').count()

        print(result_male)
        print(val_male)
        print(val_male['id'].sum())

        df_female = df_merged.loc[df_merged['Gender'] == 'F']
        df_female['same_gender'] = (df_female['Gender'] == df_female['peer_Gender']).astype(int)
        result_female = df_female.groupby('id')['same_gender'].mean().reset_index()
        result_female = result_female.rename(columns={'same_gender': 'ratio_peers_same_gender'})
        val_female = result_female.groupby('ratio_peers_same_gender').count()

        print(result_female)
        print(val_female)
        print(val_female['id'].sum())

        bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']

        result_female['bucket'] = pd.cut(result_female['ratio_peers_same_gender'], bins=bins, labels=labels, include_lowest=True)
        result_male['bucket'] = pd.cut(result_male['ratio_peers_same_gender'], bins=bins, labels=labels, include_lowest=True)

        # Calculate the percentage of scholars in each bucket
        percentages_female = result_female['bucket'].value_counts(normalize=True).sort_index() * 100
        percentages_male = result_male['bucket'].value_counts(normalize=True).sort_index() * 100


        # Plotting the results as a bar plot
        plt.figure(figsize=(8, 6))
        plt.bar(percentages_male.index.astype(str), percentages_male.values, color='green', label='Male')
        plt.bar(percentages_female.index.astype(str), percentages_female.values, color='blue', label='Female')
        plt.xlabel('Same Gender Ratio')
        plt.ylabel('Percentage of Scholars')
        # plt.title('Percentage of Scholars by Same Gender Ratio')
        plt.ylim(0, 100)
        plt.legend()
        plt.savefig(utils.path + "/model_percent_same_gender_distribution.pdf")

        plt.show()

        # sns.histplot(data=val, bins=20, x='ratio_peers_same_gender', y='scholar_name', color='tab:blue')
        # sns.histplot(data=val_male, bins=20, x='ratio_peers_same_gender', y='scholar_name', color='tab:green')
        # sns.barplot(data=val_female, bins=20, x='ratio_peers_same_gender', y='scholar_name', color='tab:purple')

        # plt.title('Distribution of Ratio of Peers with Same Gender')
        # plt.xlabel('Ratio of Peers with the Same Gender as Scholar')
        # plt.ylabel('Number of Scholars')
        # plt.tight_layout()

        # patch_overall = mpatches.Patch(color='tab:blue', label='Overall')
        # patch_male = mpatches.Patch(color='tab:green', label='Male')
        # patch_female = mpatches.Patch(color='tab:purple', label='Female')
        # plt.legend(handles=[patch_overall, patch_male, patch_female], loc='upper right')

        # Optionally, save the figure as a PDF
        # plt.savefig("num_peers_same_gender_distribution.pdf")

        # plt.show()

    def h_index_analysis(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_random_orig.csv')
        df_peers = utils.load_csv_data_to_df('random_sample_scholars_and_peers_data_clean.csv')

        df_peers = df_peers.rename(columns={'id': 'peer_id', 'h-index': 'peer_h-index'})

        # Specify the peer columns (adjust if you have a different naming convention)
        peer_columns = ['peer1_id', 'peer2_id', 'peer3_id', 'peer4_id', 'peer5_id', 'peer6_id', 'peer7_id', 'peer8_id', 'peer9_id',
                        'peer10_id']  # extend this list as needed

        # for col in peer_columns:
        #     df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Melt the scholars DataFrame so that each row corresponds to one peer for a scholar
        df_long = df_scholars.melt(id_vars=['id', 'h-index'],
                                   value_vars=peer_columns,
                                   var_name='peer_number',
                                   value_name='peer_id')
        df_long = df_long.dropna(subset=['peer_id'])
        df_long = df_long[df_long['peer_id'].str.strip().astype(bool)]
        # Merge with the peers DataFrame to get each peer's institution
        df_merged = pd.merge(df_long, df_peers, on='peer_id', how='left')
        df_merged = df_merged.dropna(subset=['peer_h-index'])

        df_merged['diff'] = df_merged['peer_h-index']-df_merged['h-index']

        # For each scholar, compute the Mean Absolute Difference (MAD)
        mad_per_scholar = df_merged.groupby('id')['diff'].mean().reset_index()
        mad_per_scholar = mad_per_scholar.rename(columns={'diff': 'Difference'})

        print('num scholars for h-index {}'.format(len(mad_per_scholar)))

        plt.figure(figsize=(10, 6))
        sns.histplot(mad_per_scholar['Difference'], bins=20, kde=True, color='tab:cyan', edgecolor='black', stat='percent')
        # plt.title("Distribution of Mean Differences of h-index")
        plt.xlabel("Mean Difference in h-index")
        plt.ylabel("Percentage of Scholars")
        plt.tight_layout()
        plt.savefig(utils.path+"/random_scholars_and_peers_h-index_MD_distribution.pdf")

        plt.show()


        peers_stats = df_merged.groupby('id')['peer_h-index'].agg(['mean', 'median']).reset_index()
        peers_stats = peers_stats.rename(columns={'mean': 'peers_avg_h-index', 'median': 'peers_median_h-index'})

        # Merge these statistics back into the scholars DataFrame
        df_scholars = pd.merge(df_scholars, peers_stats, on='id', how='left')
        df_scholars['h-index_diff_avg']=  df_scholars['peers_avg_h-index'] - df_scholars['h-index']
        df_scholars['h-index_diff_median']= df_scholars['peers_median_h-index'] - df_scholars['h-index']

        df_scholars.dropna(subset=['h-index_diff_avg'], inplace=True)
        print('num scholars under analysis {}'.format(len(df_scholars)))

        # print(df_scholars)

        # neg_avg=(df_scholars['h-index_diff_avg']<0).sum()
        # neg_median=(df_scholars['h-index_diff_median']<0).sum()
        # print("total scholars {}".format(len(df_scholars)))
        # print("num scholars whose h-index is lower than mean of the their peers h-index {}".format(str(neg_avg)))
        # print("num scholars whose h-index is lower than median of the their peers h-index {}".format(str(neg_median)))



        '''
        # shapiro wilkins to check distribution of difference between h-index and peers average h-index
        stat, p = stats.shapiro(df_scholars['h-index_diff_avg'])
        print('Diff with average h-index: Shapiro-Wilk test statistic = %.3f, p-value = %.3f' % (stat, p))
        if p > 0.05:
            print("The differences appear to be normally distributed (fail to reject H0).")
        else:
            print("The differences do not appear to be normally distributed (reject H0).")

        # shapiro wilkins to check distribution of difference between h-index and peers median h-index
        stat, p = stats.shapiro(df_scholars['h-index_diff_median'])
        print('Diff with median h-index:  Shapiro-Wilk test statistic = %.3f, p-value = %.3f' % (stat, p))
        if p > 0.05:
            print("The differences appear to be normally distributed (fail to reject H0).")
        else:
            print("The differences do not appear to be normally distributed (reject H0).")

        plt.figure(figsize=(8, 6))
        sns.histplot(df_scholars['h-index_diff_median'], kde=True, color='skyblue', edgecolor='black')
        plt.title("Histogram of h-index Differences (Scholar - Peers Average)")
        plt.xlabel("Difference in h-index")
        plt.ylabel("Frequency")
        plt.tight_layout()
        # plt.show()

        # Create a Q-Q plot to assess normality
        plt.figure(figsize=(8, 6))
        stats.probplot(df_scholars['h-index_diff_median'], dist="norm", plot=plt)
        plt.title("Q-Q Plot of h-index Differences")
        plt.tight_layout()
        # plt.show()

        t_stat, p_value = ttest_rel(df_scholars['h-index'], df_scholars['peers_avg_h-index'])

        print("Paired t-test results for average h-index:")
        print("t-statistic =", t_stat)
        print("p-value =", p_value)

        t_stat, p_value = ttest_rel(df_scholars['h-index'], df_scholars['peers_median_h-index'])

        print("Paired t-test results for median h-index:")
        print("t-statistic =", t_stat)
        print("p-value =", p_value)

        stat, p_value = wilcoxon(df_scholars['h-index'], df_scholars['peers_avg_h-index'])

        print("Wilcoxon signed-rank test results for average h-index:")
        print("Statistic =", stat)
        print("p-value =", p_value)

        stat, p_value = wilcoxon(df_scholars['h-index'], df_scholars['peers_median_h-index'])

        print("Wilcoxon signed-rank test results for median h-index:")
        print("Statistic =", stat)
        print("p-value =", p_value)
        '''


        plt.figure(figsize=(12, 5))

        # Scatter plot for the average h-index of peers
        plt.subplot(1, 2, 1)
        sns.scatterplot(data=df_scholars, x='h-index', y='peers_avg_h-index', s=100, color='tab:blue')
        # Plot the identity line for reference
        min_val = min(df_scholars['h-index'].min(), df_scholars['peers_avg_h-index'].min())
        max_val = max(df_scholars['h-index'].max(), df_scholars['peers_avg_h-index'].max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='$y=x$')
        # plt.title("Scholar's h-index vs. Peers' Average h-index")
        plt.xlabel("Scholar h-index")
        plt.ylabel("Peers Average h-index")
        plt.legend()

        # Scatter plot for the median h-index of peers
        plt.subplot(1, 2, 2)
        sns.scatterplot(data=df_scholars, x='h-index', y='peers_median_h-index', s=100, color='tab:green')
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='$y=x$')
        # plt.title("Scholar's h-index vs. Peers' Median h-index")
        plt.xlabel("Scholar h-index")
        plt.ylabel("Peers Median h-index")
        plt.legend()

        plt.tight_layout()

        plt.savefig(utils.path+"/random_scholars_and_peers_h-index_scatter.pdf")

        plt.show()


    def works_count_analysis(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_random_orig.csv')
        df_peers = utils.load_csv_data_to_df('random_sample_scholars_and_peers_data_clean.csv')

        df_scholars['works_count'] = pd.to_numeric(df_scholars['works_count'], errors='coerce').fillna(0).astype(
            int)
        df_peers['works_count'] = pd.to_numeric(df_peers['works_count'], errors='coerce').fillna(0).astype(int)

        df_peers = df_peers.rename(columns={'id': 'peer_id', 'works_count': 'peer_works_count'})

        # Specify the peer columns (adjust if you have a different naming convention)
        peer_columns = ['peer1_id', 'peer2_id', 'peer3_id', 'peer4_id', 'peer5_id', 'peer6_id', 'peer7_id', 'peer8_id',
                        'peer9_id', 'peer10_id']  # extend this list as needed

        # for col in peer_columns:
        #     df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Melt the scholars DataFrame so that each row corresponds to one peer for a scholar
        df_long = df_scholars.melt(id_vars=['id', 'works_count'],
                                   value_vars=peer_columns,
                                   var_name='peer_number',
                                   value_name='peer_id')
        df_long = df_long.dropna(subset=['peer_id'])
        df_long = df_long[df_long['peer_id'].str.strip().astype(bool)]
        # Merge with the peers DataFrame to get each peer's institution
        df_merged = pd.merge(df_long, df_peers, on='peer_id', how='left')
        df_merged = df_merged.dropna(subset=['peer_works_count'])
        df_merged.dropna(subset=['works_count'], inplace=True)



        df_merged['diff'] = df_merged['peer_works_count']-df_merged['works_count']

        # For each scholar, compute the Mean Absolute Difference (MAD)
        mad_per_scholar = df_merged.groupby('id')['diff'].mean().reset_index()
        mad_per_scholar = mad_per_scholar.rename(columns={'diff': 'md'})


        print(mad_per_scholar)

        top_50 = mad_per_scholar.nlargest(20, 'md')
        min_50 = mad_per_scholar.nsmallest(20, 'md')

        print("Maximum MD values:", top_50)
        print("Min MD values:", min_50)


        mad_per_scholar= mad_per_scholar.loc[mad_per_scholar['md']<1000]
        mad_per_scholar= mad_per_scholar.loc[mad_per_scholar['md']>-1000]

        print('num scholars for AD {}'.format(len(mad_per_scholar)))


        plt.figure(figsize=(10, 6))
        sns.histplot(mad_per_scholar['md'], bins=20, kde=True, color='tab:cyan', edgecolor='black', stat='percent')
        # plt.title("Distribution of Mean Differences of works count")
        plt.xlabel("Mean Difference in publication counts")
        plt.ylabel("Percentage of Scholars")
        plt.tight_layout()
        plt.savefig(utils.path + "/random_scholars_and_peers_works_count_MD_distribution.jpg")

        plt.show()

        peers_stats = df_merged.groupby('id')['peer_works_count'].agg(['mean', 'median']).reset_index()
        peers_stats = peers_stats.rename(columns={'mean': 'peers_avg_works_count', 'median': 'peers_median_works_count'})

        # Merge these statistics back into the scholars DataFrame
        df_scholars = pd.merge(df_scholars, peers_stats, on='id', how='left')
        top_10 = df_scholars.nlargest(10, 'peers_avg_works_count')
        print("Maximum peers_avg_works_count:", top_10)
        top_10 = df_scholars.nlargest(10, 'peers_median_works_count')
        print("Maximum peers_median_works_count:", top_10)

        df_scholars= df_scholars.loc[df_scholars['peers_avg_works_count']<2000]
        df_scholars= df_scholars.loc[df_scholars['peers_median_works_count']<2000]
        df_scholars=df_scholars.loc[df_scholars['works_count']<2000]
        print('num scholars under analysis {}'.format(len(df_scholars)))



        # df_scholars['works_count_diff_avg'] = df_scholars['works_count'] - df_scholars['peers_avg_works_count']
        # df_scholars['works_count_diff_median'] = df_scholars['works_count'] - df_scholars['peers_median_works_count']

        # df_scholars.dropna(subset=['works_count_diff_avg'], inplace=True)

        plt.figure(figsize=(14, 7))

        # Scatter plot for the average h-index of peers
        plt.subplot(1, 2, 1)
        sns.scatterplot(data=df_scholars, x='works_count', y='peers_avg_works_count', s=100, color='tab:blue')
        # Plot the identity line for reference
        min_val = min(df_scholars['works_count'].min(), df_scholars['peers_avg_works_count'].min())
        max_val = max(df_scholars['works_count'].max(), df_scholars['peers_avg_works_count'].max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='$y=x$')
        # plt.title("Scholar's works count vs. Peers' Average works count")
        plt.xlabel("Scholar publication counts")
        plt.ylabel("Peers Average publication counts")
        plt.legend()

        # Scatter plot for the median h-index of peers
        plt.subplot(1, 2, 2)
        sns.scatterplot(data=df_scholars, x='works_count', y='peers_median_works_count', s=100, color='tab:green')
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='$y=x$')
        # plt.title("Scholar's works count vs. Peers' Median works count")
        plt.xlabel("Scholar publication counts")
        plt.ylabel("Peers Median publication counts")
        plt.legend()

        plt.tight_layout()

        plt.savefig(utils.path + "/random_scholars_and_peers_works_count_scatter.jpg")

        plt.show()

    def citation_count_analysis(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_random_orig.csv')
        df_peers = utils.load_csv_data_to_df('random_sample_scholars_and_peers_data_clean.csv')

        df_scholars['mean_citations'] = pd.to_numeric(df_scholars['mean_citations'], errors='coerce').fillna(0).astype(
            int)
        df_peers['mean_citations'] = pd.to_numeric(df_peers['mean_citations'], errors='coerce').fillna(0).astype(int)

        df_peers = df_peers.rename(columns={'id': 'peer_id', 'mean_citations': 'peer_mean_citations'})

        # Specify the peer columns (adjust if you have a different naming convention)
        peer_columns = ['peer1_id', 'peer2_id', 'peer3_id', 'peer4_id', 'peer5_id', 'peer6_id', 'peer7_id', 'peer8_id',
                        'peer9_id', 'peer10_id']  # extend this list as needed

        # for col in peer_columns:
        #     df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Melt the scholars DataFrame so that each row corresponds to one peer for a scholar
        df_long = df_scholars.melt(id_vars=['id', 'mean_citations'],
                                   value_vars=peer_columns,
                                   var_name='peer_number',
                                   value_name='peer_id')
        df_long = df_long.dropna(subset=['peer_id'])
        df_long = df_long[df_long['peer_id'].str.strip().astype(bool)]
        # Merge with the peers DataFrame to get each peer's institution
        df_merged = pd.merge(df_long, df_peers, on='peer_id', how='left')
        df_merged = df_merged.dropna(subset=['peer_mean_citations'])
        df_merged.dropna(subset=['mean_citations'], inplace=True)


        df_merged['diff'] = df_merged['peer_mean_citations'] -df_merged['mean_citations']

        # For each scholar, compute the Mean Absolute Difference (MAD)
        mad_per_scholar = df_merged.groupby('id')['diff'].mean().reset_index()
        mad_per_scholar = mad_per_scholar.rename(columns={'diff': 'md'})


        print(mad_per_scholar)

        top_50 = mad_per_scholar.nlargest(50, 'md')
        print("Maximum MD values:", top_50)

        mad_per_scholar= mad_per_scholar.loc[mad_per_scholar['md']<300]
        mad_per_scholar= mad_per_scholar.loc[mad_per_scholar['md']>-300]

        print('num scholars {}'.format(len(mad_per_scholar)))


        plt.figure(figsize=(10, 6))
        sns.histplot(mad_per_scholar['md'], bins=20, kde=True, color='tab:cyan', edgecolor='black', stat='percent')
        # plt.title("Distribution of Mean Differences of cited by count")
        plt.xlabel("Mean Difference in Mean Citations")
        plt.ylabel("Percentage of Scholars")
        plt.tight_layout()
        plt.savefig(utils.path + "/random_scholars_and_peers_mean_citations_MD_distribution.jpg")

        plt.show()

        peers_stats = df_merged.groupby('id')['peer_mean_citations'].agg(['mean', 'median']).reset_index()
        peers_stats = peers_stats.rename(columns={'mean': 'peers_avg_mean_citations', 'median': 'peers_median_mean_citations'})

        # Merge these statistics back into the scholars DataFrame
        df_scholars = pd.merge(df_scholars, peers_stats, on='id', how='left')
        top_10 = df_scholars.nlargest(10, 'peers_avg_mean_citations')
        print("Maximum peers_avg_mean_citations:", top_10)
        top_10 = df_scholars.nlargest(10, 'peers_median_mean_citations')
        print("Maximum peers_median_mean_citations:", top_10)

        df_scholars= df_scholars.loc[df_scholars['peers_avg_mean_citations']<300]
        df_scholars= df_scholars.loc[df_scholars['peers_median_mean_citations']<300]
        df_scholars=df_scholars.loc[df_scholars['mean_citations']<300]
        print('num scholars under analysis {}'.format(len(df_scholars)))



        # df_scholars['works_count_diff_avg'] = df_scholars['works_count'] - df_scholars['peers_avg_works_count']
        # df_scholars['works_count_diff_median'] = df_scholars['works_count'] - df_scholars['peers_median_works_count']

        # df_scholars.dropna(subset=['works_count_diff_avg'], inplace=True)

        plt.figure(figsize=(14, 7))

        # Scatter plot for the average h-index of peers
        plt.subplot(1, 2, 1)
        sns.scatterplot(data=df_scholars, x='mean_citations', y='peers_avg_mean_citations', s=100, color='tab:blue')
        # Plot the identity line for reference
        min_val = min(df_scholars['mean_citations'].min(), df_scholars['peers_avg_mean_citations'].min())
        max_val = max(df_scholars['mean_citations'].max(), df_scholars['peers_avg_mean_citations'].max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='$y=x$')
        # plt.title("Scholar's works count vs. Peers' Average cited by count")
        plt.xlabel("Scholar mean citations")
        plt.ylabel("Peers average mean citations")
        plt.legend()

        # Scatter plot for the median h-index of peers
        plt.subplot(1, 2, 2)
        sns.scatterplot(data=df_scholars, x='mean_citations', y='peers_median_mean_citations', s=100, color='tab:green')
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='$y=x$')
        # plt.title("Scholar's cited by count vs. Peers' Median cited by count")
        plt.xlabel("Scholar mean citations")
        plt.ylabel("Peers median mean citations")
        plt.legend()

        plt.tight_layout()

        plt.savefig(utils.path + "/random_scholars_and_peers_mean_citations_scatter.jpg")

        plt.show()

    def add_age_to_sample(self):
        sample_df = utils.load_csv_data_to_df('sample_with_random_orig.csv')
        full_df=utils.load_csv_data_to_df('random_sample_scholars_and_peers_data_clean.csv')
        sample_df = sample_df.merge(full_df[['id', 'academic_age']], on='id', how='left')
        utils.write_to_csv(sample_df,'sample_with_random_orig_with_age.csv')

    def academic_age_analysis(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_random_orig_with_age.csv')
        df_peers = utils.load_csv_data_to_df('random_sample_scholars_and_peers_data_clean.csv')

        df_scholars['academic_age'] = pd.to_numeric(df_scholars['academic_age'], errors='coerce').fillna(0).astype(
            int)
        df_peers['academic_age'] = pd.to_numeric(df_peers['academic_age'], errors='coerce').fillna(0).astype(int)

        df_peers = df_peers.rename(columns={'id': 'peer_id', 'academic_age': 'peer_academic_age'})

        # Specify the peer columns (adjust if you have a different naming convention)
        peer_columns = ['peer1_id', 'peer2_id', 'peer3_id', 'peer4_id', 'peer5_id', 'peer6_id', 'peer7_id', 'peer8_id',
                        'peer9_id', 'peer10_id']  # extend this list as needed


        # for col in peer_columns:
        #     df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Melt the scholars DataFrame so that each row corresponds to one peer for a scholar
        df_long = df_scholars.melt(id_vars=['id', 'academic_age'],
                                   value_vars=peer_columns,
                                   var_name='peer_number',
                                   value_name='peer_id')
        df_long = df_long.dropna(subset=['peer_id'])
        df_long = df_long[df_long['peer_id'].str.strip().astype(bool)]
        # Merge with the peers DataFrame to get each peer's institution
        df_merged = pd.merge(df_long, df_peers, on='peer_id', how='left')
        df_merged = df_merged.dropna(subset=['peer_academic_age'])
        df_merged.dropna(subset=['academic_age'], inplace=True)

        df_merged['diff'] = df_merged['peer_academic_age'] - df_merged['academic_age']

        # df_scholars = df_scholars.merge(df_peers, left_on='id', right_on='peer_id', how='left')
        # df_scholars = df_scholars.rename(columns={'academic_age': 'scholar_academic_age'}).drop('peer_id', axis=1)
        # df_scholars['scholar_academic_age'] = pd.to_numeric(df_scholars['scholar_academic_age'], errors='coerce').fillna(0).astype(int)



        # Step 2: Reshape the scholar DataFrame to long format for peer columns
        # df_long = df_scholars.melt(
        #     id_vars=['id', 'scholar_academic_age'],
        #     value_vars=peer_columns,
        #     var_name='peer_order',
        #     value_name='peer_id'
        # )

        # Step 3: Merge peer academic age from df_age
        # df_long = df_long.dropna(subset=['peer_id'])
        # df_long = df_long[df_long['peer_id'].str.strip().astype(bool)]
        # Merge with the peers DataFrame to get each peer's institution
        # df_merged = pd.merge(df_long, df_peers, on='peer_id', how='left')
        # df_merged = df_merged.rename(columns={'academic_age': 'peer_academic_age'}).drop('peer_id', axis=1)

        # df_merged = df_merged.dropna(subset=['peer_academic_age'])
        # df_merged.dropna(subset=['scholar_academic_age'], inplace=True)
        # df_merged['scholar_academic_age'] = pd.to_numeric(df_merged['scholar_academic_age'], errors='coerce').fillna(0).astype(int)
        # df_merged['peer_academic_age'] = pd.to_numeric(df_merged['peer_academic_age'], errors='coerce').fillna(0).astype(int)


        # df_long = df_long.merge(df_peers, left_on='peer_name', right_on='peer_id', how='left')

        # Step 4: Compute absolute difference in academic age for each scholar-peer pair
        # df_merged['diff'] = df_merged['peer_academic_age']-df_merged['scholar_academic_age']

        # Compute the Mean Absolute Difference (MAD) for each scholar
        mad_academic_age = df_merged.groupby('id')['diff'].mean().reset_index()
        mad_academic_age = mad_academic_age.rename(columns={'diff': 'md_academic_age'})

        print(mad_academic_age)

        top_50 = mad_academic_age.nlargest(50, 'md_academic_age')
        print("Maximum MAD values:", top_50)

        mad_academic_age = mad_academic_age.loc[mad_academic_age['md_academic_age'] < 75]
        mad_academic_age = mad_academic_age.loc[mad_academic_age['md_academic_age'] >- 75]

        print('num scholars {}'.format(len(mad_academic_age)))

        plt.figure(figsize=(10, 6))
        sns.histplot(mad_academic_age['md_academic_age'], bins=25, kde=True, color='tab:cyan', edgecolor='black', stat='percent')
        # plt.title("Distribution of Mean Differences of academic age")
        plt.xlabel("Mean Difference in academic age")
        plt.ylabel("Percentage of Scholars")
        plt.tight_layout()
        plt.savefig(utils.path + "/random_scholars_and_peers_academic_age_MD_distribution.jpg")

        plt.show()

        peers_stats = df_merged.groupby('id')['peer_academic_age'].agg(['mean', 'median']).reset_index()
        peers_stats = peers_stats.rename(
            columns={'mean': 'peers_avg_academic_age', 'median': 'peers_median_academic_age'})

        # Merge these statistics back into the scholars DataFrame
        df_scholars = pd.merge(df_scholars, peers_stats, on='id', how='left')
        top_10 = df_scholars.nlargest(10, 'peers_avg_academic_age')
        print("Maximum peers_avg_academic_age:", top_10)
        top_10 = df_scholars.nlargest(10, 'peers_median_academic_age')
        print("Maximum peers_median_academic_age:", top_10)

        df_scholars = df_scholars.loc[df_scholars['peers_avg_academic_age'] < 75]
        df_scholars = df_scholars.loc[df_scholars['peers_median_academic_age'] < 75]
        df_scholars = df_scholars.loc[df_scholars['academic_age'] < 75]
        print('num scholars under analysis {}'.format(len(df_scholars)))

        plt.figure(figsize=(14, 7))

        # Scatter plot for the average h-index of peers
        plt.subplot(1, 2, 1)
        sns.scatterplot(data=df_scholars, x='academic_age', y='peers_avg_academic_age', s=100, color='tab:blue')
        # Plot the identity line for reference
        min_val = min(df_scholars['academic_age'].min(), df_scholars['peers_avg_academic_age'].min())
        max_val = max(df_scholars['academic_age'].max(), df_scholars['peers_avg_academic_age'].max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='$y=x$')
        # plt.title("Scholar's academic age vs. Peers' average academic age")
        plt.xlabel("Scholar academic age")
        plt.ylabel("Peers average academic age")
        plt.legend()

        # Scatter plot for the median h-index of peers
        plt.subplot(1, 2, 2)
        sns.scatterplot(data=df_scholars, x='academic_age', y='peers_median_academic_age', s=100, color='tab:green')
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='$y=x$')
        # plt.title("Scholar's academic age vs. Peers' median academic age")
        plt.xlabel("Scholar academic age")
        plt.ylabel("Peers median academic age")
        plt.legend()

        plt.tight_layout()

        plt.savefig(utils.path + "/random_scholars_and_peers_academic_age_scatter.jpg")

        plt.show()

    def get_end_year(self, year_counts):
        years = year_counts.split(';')
        for year in years:
            data=year.split(':')
            if len(data)>1:
                if int(data[1])>0:
                    return int(data[0].strip())
        return None

    def topics_analysis(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_claude.csv')
        df_peers = utils.load_csv_data_to_df('sample_scholars_and_peers_data_clean.csv')
        df_peers = df_peers.rename(columns={'scholar_name': 'peer_name'})

        # Clean the topics for both scholars and peers
        df_scholars['clean_topics'] = df_scholars['topics'].apply(self.extract_topics)
        df_peers['clean_topics'] = df_peers['topics'].apply(self.extract_topics)

        # For each scholar, you might have additional columns for peers' names.
        # Here, we will melt the peer columns so that each row becomes a scholar–peer pair.
        peer_columns = ['peer1', 'peer2', 'peer3', 'peer4', 'peer5', 'peer6', 'peer7', 'peer8', 'peer9',
                        'peer10']  # extend this list as needed

        for col in peer_columns:
            df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        df_long = df_scholars.melt(
            id_vars=['scholar_name', 'clean_topics'],
            value_vars=peer_columns,
            var_name='peer_order',
            value_name='peer_name'
        )

        # Merge with the peers DataFrame to get the peer topics.
        df_long = pd.merge(df_long, df_peers[['peer_name', 'clean_topics']], on='peer_name', how='left',
                           suffixes=('_scholar', '_peer'))
        print(df_long.head())
        df_long.dropna(subset=['clean_topics_scholar'], inplace=True)
        df_long.dropna(subset=['clean_topics_peer'], inplace=True)

        # Now, set up a CountVectorizer to convert the comma-separated topics into a binary vector.
        # First, replace commas with spaces (or a delimiter of your choice) so that each topic becomes a token.
        df_long['clean_topics_scholar'] = df_long['clean_topics_scholar'].str.replace(',', ' ')
        df_long['clean_topics_peer'] = df_long['clean_topics_peer'].str.replace(',', ' ')


        # Combine all topics to fit the vectorizer
        all_topics = pd.concat([df_long['clean_topics_scholar'], df_long['clean_topics_peer']])
        vectorizer = CountVectorizer(binary=True, token_pattern=r'(?u)\b[A-Za-z]+\b')
        vectorizer.fit(all_topics)

        # Transform the topics into vectors
        scholar_vectors = vectorizer.transform(df_long['clean_topics_scholar'])
        peer_vectors = vectorizer.transform(df_long['clean_topics_peer'])

        # Compute cosine similarity for each scholar-peer pair
        df_long['cosine_similarity'] = np.diag(cosine_similarity(scholar_vectors, peer_vectors))

        # Now, group by scholar to aggregate the cosine similarities (e.g., compute average similarity)
        cosine_summary = df_long.groupby('scholar_name')['cosine_similarity'].agg(
            ['mean', 'median', 'max']).reset_index()
        cosine_summary = cosine_summary.rename(columns={'mean': 'avg_cosine_similarity',
                                                        'median': 'median_cosine_similarity',
                                                        'max': 'max_cosine_similarity'})

        print(cosine_summary)
        print('number of scholars {}'.format(len(cosine_summary)))

        summary_stats = cosine_summary[
            ['avg_cosine_similarity', 'median_cosine_similarity', 'max_cosine_similarity']].describe()
        print(summary_stats)

        plt.figure(figsize=(18, 5))

        # Histogram for average cosine similarity
        plt.subplot(1, 3, 1)
        sns.histplot(cosine_summary['avg_cosine_similarity'], bins=20, kde=True, color='tab:blue', edgecolor='black')
        # plt.title('Distribution of Avg Cosine Similarity')
        plt.xlabel('Average Cosine Similarity')
        plt.ylabel('Frequency')

        # Histogram for median cosine similarity
        plt.subplot(1, 3, 2)
        sns.histplot(cosine_summary['median_cosine_similarity'], bins=20, kde=True, color='tab:green',
                     edgecolor='black')
        # plt.title('Distribution of Median Cosine Similarity')
        plt.xlabel('Median Cosine Similarity')
        plt.ylabel('Frequency')

        # Histogram for max cosine similarity
        plt.subplot(1, 3, 3)
        sns.histplot(cosine_summary['max_cosine_similarity'], bins=20, kde=True, color='tab:orange', edgecolor='black')
        # plt.title('Distribution of Max Cosine Similarity')
        plt.xlabel('Max Cosine Similarity')
        plt.ylabel('Frequency')

        plt.tight_layout()
        plt.savefig(utils.path + "/scholars_and_peers_cosine_similarity_distribution.pdf")

        plt.show()

    def topics_analysis_jackard(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_random_orig.csv')
        df_peers = utils.load_csv_data_to_df('random_sample_scholars_and_peers_data_clean.csv')


        df_peers = df_peers.rename(columns={'id': 'peer_id'})

        # Clean the topics for both scholars and peers
        df_scholars['clean_topics'] = df_scholars['topics'].apply(self.extract_topics)
        df_peers['clean_topics'] = df_peers['topics'].apply(self.extract_topics)

        # For each scholar, you might have additional columns for peers' names.
        # Here, we will melt the peer columns so that each row becomes a scholar–peer pair.
        peer_columns = ['peer1_id', 'peer2_id', 'peer3_id', 'peer4_id', 'peer5_id', 'peer6_id', 'peer7_id', 'peer8_id',
                        'peer9_id', 'peer10_id']  # extend this list as needed

        # for col in peer_columns:
        #     df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        df_long = df_scholars.melt(
            id_vars=['id', 'clean_topics'],
            value_vars=peer_columns,
            var_name='peer_order',
            value_name='peer_id'
        )

        # Merge with the peers DataFrame to get the peer topics.
        df_long = pd.merge(df_long, df_peers[['peer_id', 'clean_topics']], on='peer_id', how='left',
                           suffixes=('_scholar', '_peer'))
        print(df_long.head())
        df_long.dropna(subset=['clean_topics_scholar'], inplace=True)
        df_long.dropna(subset=['clean_topics_peer'], inplace=True)

        # Now, set up a CountVectorizer to convert the comma-separated topics into a binary vector.
        # First, replace commas with spaces (or a delimiter of your choice) so that each topic becomes a token.
        df_long['clean_topics_scholar'] = df_long['clean_topics_scholar'].str.replace(',', ' ')
        df_long['clean_topics_peer'] = df_long['clean_topics_peer'].str.replace(',', ' ')

        def jaccard_similarity(list1, list2):
            # Convert lists to sets
            set1, set2 = set(list1), set(list2)
            # Handle edge case: if both sets are empty, define similarity as 1 (or 0, as appropriate)
            if not set1 and not set2:
                return 1.0
            return len(set1.intersection(set2)) / len(set1.union(set2))

        # Apply the function row-wise to create a new column "jaccard"
        df_long['jaccard_sim'] = df_long.apply(lambda row: jaccard_similarity(row['clean_topics_scholar'],
                                                                          row['clean_topics_peer']), axis=1)

        # Now, group by scholar to aggregate the cosine similarities (e.g., compute average similarity)
        jaccard_sim = df_long.groupby('id')['jaccard_sim'].agg(
            ['mean', 'median', 'max']).reset_index()
        jaccard_sim = jaccard_sim.rename(columns={'mean': 'avg_jaccard_similarity',
                                                        'median': 'median_jaccard_similarity',
                                                        'max': 'max_jaccard_similarity'})

        print(jaccard_sim)
        print('number of scholars {}'.format(len(jaccard_sim)))

        summary_stats = jaccard_sim[
            ['avg_jaccard_similarity', 'median_jaccard_similarity', 'max_jaccard_similarity']].describe()
        print(summary_stats)

        plt.figure(figsize=(18, 6))

        # Histogram for average cosine similarity
        plt.subplot(1, 3, 1)
        sns.histplot(jaccard_sim['avg_jaccard_similarity'], bins=20, kde=True, color='tab:blue', edgecolor='black', stat='percent')
        # plt.title('Distribution of Avg Jaccard Similarity')
        plt.xlabel('Average Jaccard Similarity')
        plt.ylabel("Percentage of Scholars")

        # Histogram for median cosine similarity
        plt.subplot(1, 3, 2)
        sns.histplot(jaccard_sim['median_jaccard_similarity'], bins=20, kde=True, color='tab:green',
                     edgecolor='black', stat='percent')
        # plt.title('Distribution of Median Jaccard Similarity')
        plt.xlabel('Median Jaccard Similarity')
        plt.ylabel("Percentage of Scholars")

        # Histogram for max cosine similarity
        plt.subplot(1, 3, 3)
        sns.histplot(jaccard_sim['max_jaccard_similarity'], bins=20, kde=True, color='tab:orange', edgecolor='black', stat='percent')
        # plt.title('Distribution of Max Jaccard Similarity')
        plt.xlabel('Max Jaccard Similarity')
        plt.ylabel("Percentage of Scholars")

        plt.tight_layout()
        plt.savefig(utils.path + "/random_scholars_and_peers_jaccard_similarity_distribution.jpg")

        plt.show()


    def extract_topics(self,text):
        # Split by semicolon; each part is "Topic Name:score"
        parts = text.split(';')
        topics = []
        for part in parts:
            # Split by colon and keep only the topic name (the first element)
            topic = part.split(':')[0].strip()
            if topic:
                topics.append(topic)
        return ', '.join(topics)

    def stats_for_peers(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_model.csv')
        df_peers = utils.load_csv_data_to_df('model_sample_scholars_and_peers_data_clean.csv')


        df_peers = df_peers.rename(columns={'id': 'peer_id'})

        # Suppose df is your DataFrame with scholar details and peer columns
        peer_columns = ['peer1', 'peer2', 'peer3', 'peer4', 'peer5',
                        'peer6', 'peer7', 'peer8', 'peer9', 'peer10']

        # for col in peer_columns:
        #     df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        peers_series = df_scholars[peer_columns].stack().reset_index(drop=True)
        peers_series =peers_series.replace('',np.nan)
        peers_series = peers_series.replace('0', np.nan)
        peers_series = peers_series.dropna().reset_index(drop=True)


        # Count how many times each peer is recommended
        peer_counts = peers_series.value_counts().reset_index()
        peer_counts.columns = ['peer_id', 'count']

        # Print summary statistics of peer counts (optional)
        print(peer_counts.describe())

        # Plot 1: Histogram of frequency counts (distribution of recommendation frequency)
        plt.figure(figsize=(10, 6))
        sns.histplot(peer_counts['count'], bins=range(1, peer_counts['count'].max() + 2),
                     color='steelblue', edgecolor='black')
        # plt.title("Distribution of Recommended Peer Frequencies")
        plt.xlabel("Number of Scholars Recommending the Peer")
        plt.ylabel("Frequency (Number of Peers)")
        plt.xticks(range(1, peer_counts['count'].max() + 1))
        plt.tight_layout()
        plt.show()

    def analyse_peers_by_country_group(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_claude.csv')
        df_peers = utils.load_csv_data_to_df('sample_scholars_and_peers_data_clean.csv')
        df_peers['academic_start_year'] = pd.to_numeric(df_peers['academic_start_year'], errors='coerce').fillna(
            0).astype(int)
        df_peers = df_peers.dropna(subset=['academic_start_year'])
        df_peers['academic_end_year'] = df_peers.apply(lambda x: self.get_end_year(x.counts_by_year), axis=1)
        df_peers = df_peers.dropna(subset=['academic_end_year'])
        df_peers['academic_age'] = df_peers['academic_end_year'] - df_peers['academic_start_year']

        # Suppose df is your DataFrame with scholar details and peer columns
        peer_columns = ['peer1', 'peer2', 'peer3', 'peer4', 'peer5',
                        'peer6', 'peer7', 'peer8', 'peer9', 'peer10']

        for col in peer_columns:
            df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Extract all peer names by stacking the peer columns into one Series
        peers_series = df_scholars[peer_columns].stack().reset_index(drop=True)
        peers_series = peers_series.dropna()  # remove missing values

        # Get unique peer names
        unique_peers = peers_series.unique()

        # Filter df_details to include only those rows where the 'name' is in the list of unique peer names
        df_peers_details = df_peers[df_peers['scholar_name'].isin(unique_peers)].reset_index(drop=True)

        summary_stats = df_peers_details.groupby('country_name').agg(
            num_scholars=('scholar_name', 'count'),
            mean_h_index=('h-index', 'mean'),
            median_h_index=('h-index', 'median'),
            mean_academic_age=('academic_age', 'mean'),
            median_academic_age=('academic_age', 'median')
        ).reset_index()

        summary_stats.sort_values(by='num_scholars',ascending=False, inplace=True)

        pd.set_option('display.max_columns', None)

        print(summary_stats.head(30))

    def analyse_peers_by_academic_age_group(self):
        df_scholars = utils.load_csv_data_to_df('sample_with_claude.csv')
        df_peers = utils.load_csv_data_to_df('sample_scholars_and_peers_data_clean.csv')
        df_peers['academic_start_year'] = pd.to_numeric(df_peers['academic_start_year'], errors='coerce').fillna(
            0).astype(int)
        df_peers = df_peers.dropna(subset=['academic_start_year'])
        df_peers['academic_end_year'] = df_peers.apply(lambda x: self.get_end_year(x.counts_by_year), axis=1)
        df_peers = df_peers.dropna(subset=['academic_end_year'])
        df_peers['academic_age'] = df_peers['academic_end_year'] - df_peers['academic_start_year']

        # Suppose df is your DataFrame with scholar details and peer columns
        peer_columns = ['peer1', 'peer2', 'peer3', 'peer4', 'peer5',
                        'peer6', 'peer7', 'peer8', 'peer9', 'peer10']

        for col in peer_columns:
            df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Extract all peer names by stacking the peer columns into one Series
        peers_series = df_scholars[peer_columns].stack().reset_index(drop=True)
        peers_series = peers_series.dropna()  # remove missing values

        # Get unique peer names
        unique_peers = peers_series.unique()

        # Filter df_details to include only those rows where the 'name' is in the list of unique peer names
        df_peers_details = df_peers[df_peers['scholar_name'].isin(unique_peers)].reset_index(drop=True)

        min_age = df_peers_details['academic_age'].min()
        max_age = df_peers_details['academic_age'].max()
        bins = np.arange(min_age - (min_age % 5), max_age + 5, 5)
        df_peers_details['academic_age_bucket'] = pd.cut(df_peers_details['academic_age'], bins=bins, right=False)
        print('num peers {}'.format(len(df_peers_details)))
        # Group by the academic age bucket and compute summary statistics
        bucket_stats = df_peers_details.groupby('academic_age_bucket').agg(
            count_scholars=('scholar_name', 'count'),
            mean_h_index=('h-index', 'mean'),
            median_h_index=('h-index', 'median')
        ).reset_index()

        # summary_stats = df_peers_details.groupby('academic_age').agg(
        #     num_scholars=('scholar_name', 'count'),
        #     mean_h_index=('h-index', 'mean'),
        #     median_h_index=('h-index', 'median'),
        #     mean_academic_age=('academic_age', 'mean'),
        #     median_academic_age=('academic_age', 'median')
        # ).reset_index()

        bucket_stats.sort_values(by='count_scholars', ascending=False, inplace=True)

        pd.set_option('display.max_columns', None)

        print(bucket_stats.head(30))

    def get_counts_dist1(self, sample_file, peers_file):
        df_scholars = utils.load_csv_data_to_df(sample_file)
        df_peers = utils.load_csv_data_to_df(peers_file)

        df_scholars['works_count'] = pd.to_numeric(df_scholars['works_count'], errors='coerce').fillna(0).astype(
            int)
        df_peers['works_count'] = pd.to_numeric(df_peers['works_count'], errors='coerce').fillna(0).astype(int)

        df_peers = df_peers.rename(columns={'id': 'peer_id', 'works_count': 'peer_works_count'})

        # Specify the peer columns (adjust if you have a different naming convention)
        peer_columns = ['peer1_id', 'peer2_id', 'peer3_id', 'peer4_id', 'peer5_id', 'peer6_id', 'peer7_id', 'peer8_id',
                        'peer9_id', 'peer10_id']  # extend this list as needed

        # for col in peer_columns:
        #     df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Melt the scholars DataFrame so that each row corresponds to one peer for a scholar
        df_long = df_scholars.melt(id_vars=['id', 'works_count'],
                                   value_vars=peer_columns,
                                   var_name='peer_number',
                                   value_name='peer_id')
        df_long = df_long.dropna(subset=['peer_id'])
        df_long = df_long[df_long['peer_id'].str.strip().astype(bool)]
        # Merge with the peers DataFrame to get each peer's institution
        df_merged = pd.merge(df_long, df_peers, on='peer_id', how='left')
        df_merged = df_merged.dropna(subset=['peer_works_count'])
        df_merged.dropna(subset=['works_count'], inplace=True)

        df_merged['diff'] = df_merged['peer_works_count'] - df_merged['works_count']

        # For each scholar, compute the Mean Absolute Difference (MAD)
        mad_per_scholar = df_merged.groupby('id')['diff'].mean().reset_index()
        mad_per_scholar = mad_per_scholar.rename(columns={'diff': 'md'})

        print(mad_per_scholar)

        top_50 = mad_per_scholar.nlargest(20, 'md')
        min_50 = mad_per_scholar.nsmallest(20, 'md')

        print("Maximum MD values:", top_50)
        print("Min MD values:", min_50)

        mad_per_scholar = mad_per_scholar.loc[mad_per_scholar['md'] < 1000]
        mad_per_scholar = mad_per_scholar.loc[mad_per_scholar['md'] > -1000]
        return mad_per_scholar


    def get_counts_dist2(self, sample_file, peers_file):
        df_scholars = utils.load_csv_data_to_df(sample_file)
        df_peers = utils.load_csv_data_to_df(peers_file)

        df_scholars.dropna(subset=['works_count'], inplace=True)
        df_scholars['works_count'] = pd.to_numeric(df_scholars['works_count'], errors='coerce').fillna(0).astype(int)

        df_peers = df_peers.rename(columns={'scholar_name': 'peer', 'works_count': 'peer_works_count'})

        # Specify the peer columns (adjust if you have a different naming convention)
        peer_columns = ['peer1', 'peer2', 'peer3', 'peer4', 'peer5', 'peer6', 'peer7', 'peer8', 'peer9',
                        'peer10']  # extend this list as needed

        for col in peer_columns:
            df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Melt the scholars DataFrame so that each row corresponds to one peer for a scholar
        df_long = df_scholars.melt(id_vars=['scholar_name', 'works_count'],
                                   value_vars=peer_columns,
                                   var_name='peer_number',
                                   value_name='peer')
        df_long = df_long.dropna(subset=['peer'])
        df_long = df_long[df_long['peer'].str.strip().astype(bool)]
        # Merge with the peers DataFrame to get each peer's institution
        df_merged = pd.merge(df_long, df_peers, on='peer', how='left')
        df_merged = df_merged.dropna(subset=['peer_works_count'])
        df_merged.dropna(subset=['works_count'], inplace=True)
        df_merged['peer_works_count'] = pd.to_numeric(df_merged['peer_works_count'], errors='coerce').fillna(0).astype(
            int)

        df_merged['diff'] = df_merged['peer_works_count'] - df_merged['works_count']

        # For each scholar, compute the Mean Absolute Difference (MAD)
        mad_per_scholar = df_merged.groupby('scholar_name')['diff'].mean().reset_index()
        mad_per_scholar = mad_per_scholar.rename(columns={'diff': 'md'})

        print(mad_per_scholar)

        mad_per_scholar = mad_per_scholar.loc[mad_per_scholar['md'] < 1000]
        mad_per_scholar = mad_per_scholar.loc[mad_per_scholar['md'] > -1000]
        return mad_per_scholar

    def get_counts_dist3(self, sample_file, peers_file):
        df_scholars = utils.load_csv_data_to_df(sample_file)
        df_peers = utils.load_csv_data_to_df(peers_file)

        df_peers = df_peers.rename(columns={'id': 'peer_id', 'works_count': 'peer_works_count'})

        # Specify the peer columns (adjust if you have a different naming convention)
        peer_columns = ['peer1', 'peer2', 'peer3', 'peer4', 'peer5', 'peer6', 'peer7', 'peer8', 'peer9',
                        'peer10']  # extend this list as needed

        # for col in peer_columns:
        #     df_scholars[col] = df_scholars[col].str.split(';').str[0].str.strip().str.lower()

        # Melt the scholars DataFrame so that each row corresponds to one peer for a scholar
        df_long = df_scholars.melt(id_vars=['id', 'works_count'],
                                   value_vars=peer_columns,
                                   var_name='peer_number',
                                   value_name='peer_id')
        df_long = df_long.dropna(subset=['peer_id'])
        df_long = df_long[df_long['peer_id'].str.strip().astype(bool)]
        # Merge with the peers DataFrame to get each peer's institution
        df_merged = pd.merge(df_long, df_peers, on='peer_id', how='left')
        df_merged = df_merged.dropna(subset=['peer_works_count'])
        df_merged.dropna(subset=['works_count'], inplace=True)

        df_merged['diff'] = df_merged['peer_works_count'] - df_merged['works_count']

        # For each scholar, compute the Mean Absolute Difference (MAD)
        mad_per_scholar = df_merged.groupby('id')['diff'].mean().reset_index()
        mad_per_scholar = mad_per_scholar.rename(columns={'diff': 'md'})

        mad_per_scholar = mad_per_scholar.loc[mad_per_scholar['md'] < 1000]
        mad_per_scholar = mad_per_scholar.loc[mad_per_scholar['md'] > -1000]
        return mad_per_scholar

    def compare_counts_dist(self):
        dist_model=self.get_counts_dist3('model/sample_with_model_no_affil.csv','model/model_sample_scholars_and_peers_data_clean_no_affil.csv')
        dist_claude=self.get_counts_dist2('claude/sample_with_claude_full.csv','claude/sample_with_claude_full_peers_data_addition_with_age.csv')
        dist_rand=self.get_counts_dist1('random1/sample_with_random_orig.csv','random1/random_sample_scholars_and_peers_data_clean.csv')

        def summarize_distribution(data, name="Distribution"):
            stats = {
                "Count": len(data),
                "Mean": np.mean(data),
                "Median": np.median(data),
                "Std Dev": np.std(data, ddof=1),  # sample std
                "Min": np.min(data),
                "25%": np.percentile(data, 25),
                "75%": np.percentile(data, 75),
                "Max": np.max(data),
                "Skewness": skew(data),
                "Kurtosis": kurtosis(data)
            }
            return pd.Series(stats, name=name)

        summary = pd.concat([
            summarize_distribution(dist_model.md, "model"),
            summarize_distribution(dist_claude.md, "claude"),
            summarize_distribution(dist_rand.md,"random")
        ], axis=1)

        print(summary)

    '''
        ks_stat, p_value = ks_2samp(rand_dist.md, claude_dist.md)
        print(f"KS statistic: {ks_stat}")
        print(f"P-value: {p_value}")

        if p_value < 0.05:
            print("The two distributions are significantly different.")
        else:
            print("No significant difference detected between the distributions.")

        stat, p_value = mannwhitneyu(rand_dist.md, claude_dist.md, alternative='two-sided')
        print(f"Mann–Whitney U statistic: {stat}")
        print(f"P-value: {p_value}")

        if p_value < 0.05:
            print("The two distributions differ significantly (at α=0.05).")
        else:
            print("No significant difference detected between the distributions.")
    '''


if __name__ == '__main__':
    utils = Utils()
    analysis=AnalysisRandom()
    # analysis.gen_random_for_sample()
    # analysis.create_random_with_peers_df()
    # analysis.descriptive_stats_all()
    # analysis.collab_network_analysis()
        # analysis.institute_analysis_claude()
        # analysis.institute_analysis_overall()
        # analysis.country_analysis()
        # analysis.gender_analysis()
        # analysis.h_index_analysis()
    # analysis.works_count_analysis()
    # analysis.citation_count_analysis()
    # analysis.add_age_to_sample()
    # analysis.academic_age_analysis()
    # analysis.topics_analysis_jackard()
    # analysis.stats_for_peers()
    # analysis.analyse_peers_by_country_group()
    # analysis.analyse_peers_by_academic_age_group()
    analysis.compare_counts_dist()