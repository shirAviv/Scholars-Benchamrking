from utils import Utils
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import scipy.stats as stats
from scipy.stats import chisquare
from scipy.stats import ks_2samp
from scipy.stats import spearmanr

class GenSample:

    def __init__(self):
        self.df=utils.load_csv_data_to_df('scholars_data_clean_with_age.csv')
        self.df['works_count'] = pd.to_numeric(self.df['works_count'], errors='coerce').fillna(0).astype(int)
        self.df['cited_by_count'] = pd.to_numeric(self.df['cited_by_count'], errors='coerce').fillna(0).astype(int)
        self.df['mean_citations'] = pd.to_numeric(self.df['mean_citations'], errors='coerce').fillna(0).astype(int)

        # self.df['h-index'] = pd.to_numeric(self.df['h-index'], errors='coerce').fillna(0).astype(int)

        self.df=self.df.loc[self.df['works_count']>0]
        # self.df.fillna({'Gender','unknown'}, inplace=True)



    def bins_by_column(self, col_name, df):
        df_sorted = df.sort_values(by=col_name)

        # Divide into 10 equal bins
        bins = pd.qcut(df_sorted[col_name], q=20)

        # Get lowest and highest value for each bin
        bin_ranges = bins.unique().categories  # Extract bin ranges
        bin_ranges_df = pd.DataFrame({
            'Bin': [f"Bin {i + 1}" for i in range(20)],
            'Low': [interval.left for interval in bin_ranges],
            'High': [interval.right for interval in bin_ranges],
            'Diff': [interval.right-interval.left for interval in bin_ranges]
        })

        # print(bin_ranges_df)
        return bin_ranges_df

    def topics_dist(self, df):

        topic_counts = {}
        for row in df['topics']:
            # print(row)
            topic_pairs = row.split(';')
            # Process each topic-value pair
            for pair in topic_pairs:
                if pair:  # Skip empty entries
                    topic, value = pair.rsplit(':', 1)
                    # print(topic+':'+value)
                    topic_counts[topic] = topic_counts.get(topic, 0) + int(value)

        # Convert the dictionary to a DataFrame for display
        distribution_df = pd.DataFrame(list(topic_counts.items()), columns=['Topic', 'Count'])
        sum_topics=distribution_df['Count'].sum()
        print(sum_topics)
        distribution_df['Frequency']=distribution_df.apply(lambda x: x.Count/sum_topics, axis=1)
        # Sort the DataFrame by count in descending order
        distribution_df = distribution_df.sort_values(by='Count', ascending=False)
        print(len(distribution_df))
        print(distribution_df.head(20))
        # Plot the topic distribution
        # plt.figure(figsize=(10, 6))
        # plt.barh(distribution_df['Topic'], distribution_df['Count'], color='skyblue')
        # plt.xlabel('Count', fontsize=12)
        # plt.ylabel('Topics', fontsize=12)
        # plt.title('Distribution of Topics', fontsize=14)
        # plt.gca().invert_yaxis()  # Invert y-axis for better readability
        # plt.tight_layout()
        # plt.show()

    def topics_dist_top_10(self, df):

        topic_counts = {}
        for row in df['topics']:
            # print(row)
            topic_pairs = row.split(';')
            # Process each topic-value pair
            count=0
            for pair in topic_pairs:
                if count==5:
                    break
                if pair:  # Skip empty entries
                    topic, value = pair.rsplit(':', 1)
                    # print(topic+':'+value)
                    topic_counts[topic] = topic_counts.get(topic, 0) + int(value)
                    count+=1

        # Convert the dictionary to a DataFrame for display
        distribution_df = pd.DataFrame(list(topic_counts.items()), columns=['Topic', 'Count'])
        # sum_topics = distribution_df['Count'].sum()
        # print(sum_topics)
        # distribution_df['Frequency'] = distribution_df.apply(lambda x: x.Count / sum_topics, axis=1)
        # Sort the DataFrame by count in descending order
        distribution_df = distribution_df.sort_values(by='Count', ascending=False)
        print(len(distribution_df))
        # print(distribution_df.head(20))
        return distribution_df

    def gender_dist(self, df):
        gender_freq = df['Gender'].value_counts(normalize=True)
        gender_freq=gender_freq[:6]
        print(gender_freq)
        return gender_freq

    def country_dist(self, df):
        country_freq = df['country_name'].value_counts(normalize=True)
        # print(country_freq.head(20))
        return country_freq

    def country_small_to_other(self):
        country_counts = self.df['country_name'].value_counts()

        # Create a new column: keep country name if it appears more than 20 times, otherwise set as 'Other'
        self.df['country_grouped'] = self.df['country_name'].map(lambda x: x if country_counts[x] > 20 else 'Other')

        # Display results
        # print(self.df.head(20))
    def gen_sample(self):
        # ids=self.df['id']
        # print(len(ids))
        # print(sampled_df)
        total_sample_size = 2300
        df_sampled = self.df.sample(n=total_sample_size)

        # df_sampled = self.df.groupby(['country_name'], group_keys=False).apply(
        #     lambda x: x.sample(n=max(1, int(len(x) / len(self.df) * total_sample_size)), random_state=42)
        # )
        return df_sampled

    def verify_sample(self,sample_df):
        df_original_topics_dist= genSample.topics_dist_top_10(self.df)
        df_sampled_topics_dist=genSample.topics_dist_top_10(sample_df)


        original_counts = df_original_topics_dist.set_index('Topic')['Count']
        sampled_counts = df_sampled_topics_dist.set_index('Topic')['Count']

        # Ensure both Series have the same topics (only intersection)
        # all_topics = original_counts.index.union(sampled_counts.index)  # Get all unique topics
        intersect_topics = original_counts.index.intersection(sampled_counts.index)  # Get all unique topics
        print('intersect size {}'.format(len(intersect_topics)))
        original_counts = original_counts.reindex(intersect_topics, fill_value=0)
        sampled_counts = sampled_counts.reindex(intersect_topics, fill_value=0)

        original_proportions = original_counts / original_counts.sum()
        sample_proportions = sampled_counts / sampled_counts.sum()
        print('ratio topics: original {}, sample {}'.format(original_proportions, sample_proportions))

        # Perform Chi-Square Test
        chi2_stat, p_value = chisquare(f_obs=sample_proportions, f_exp=original_proportions)

        print(f"Chi-Square Statistic: {chi2_stat}")
        print(f"P-value: {p_value}")


        # Interpretation
        if p_value >= 0.05:
            print("✅ The sample preserves the original topic distribution (not significantly different).")
        else:
            print("⚠️ The sample significantly differs from the original distribution.")
            return False

        original_counts = self.df['country_grouped'].value_counts(normalize=True)  # Proportions
        sampled_counts = sample_df['country_grouped'].value_counts(normalize=True)  # Proportions
        # print(original_counts)
        # Align the indices (some categories may not appear in the sample)
        sampled_counts = sampled_counts.reindex(original_counts.index, fill_value=0)
        # print(sampled_counts)
        print('ratio country: original {}, sample {}'.format(original_counts * len(sample_df), sampled_counts * len(sample_df)))

        # Perform Chi-Square Goodness-of-Fit Test
        chi2_stat, p_value = chisquare(f_obs=sampled_counts * len(sample_df),
                                       f_exp=original_counts * len(sample_df))

        print(f"Chi-Square Statistic: {chi2_stat}")
        print(f"P-value: {p_value}")
        if p_value>0.05:
            print('✅ countries match successful. continue..')
        else:
            print("⚠️ The sample distribution significantly differs from the original for countries.")
            return False


        original_counts = self.df['Gender'].value_counts(normalize=True)  # Proportions
        sampled_counts = sample_df['Gender'].value_counts(normalize=True)  # Proportions

        # Align the indices (some categories may not appear in the sample)
        sampled_counts = sampled_counts.reindex(original_counts.index, fill_value=0)

        print('ratio gender: original {}, sample {}'.format(original_counts * len(sample_df), sampled_counts * len(sample_df)))

        # Perform Chi-Square Goodness-of-Fit Test
        chi2_stat, p_value = chisquare(f_obs=sampled_counts * len(sample_df),
                                       f_exp=original_counts * len(sample_df))

        print(f"Chi-Square Statistic: {chi2_stat}")
        print(f"P-value: {p_value}")
        if p_value>0.05:
            print('✅ gender match successful. continue..')
        else:
            print("⚠️ The sample distribution significantly differs from the original for gender.")
            # return False

        bins_df=self.bins_by_column('works_count', self.df)
        bins_sample_df=self.bins_by_column('works_count', sample_df)

        print('ratio works count: original {}, sample {}'.format(bins_df, bins_sample_df))

        p_value=self.check_dist_for_test(bins_df['Low'], bins_sample_df['Low'])

        if p_value>0.05:
            print('✅ match for works count successful. continue..')
        else:
            print("⚠️ The sample distribution significantly differs from the original for works count.")
            # return False

        bins_df=self.bins_by_column('mean_citations', genSample.df)
        bins_sample_df=self.bins_by_column('mean_citations', sample_df)
        print('ratio mean_citations: original {}, sample {}'.format(bins_df, bins_sample_df))

        self.check_dist_for_test(bins_df['Low'], bins_sample_df['Low'])

        if p_value > 0.05:
            print('✅ match for mean_citations successful. continue..')
        else:
            print("⚠️ The sample distribution significantly differs from the original for mean_citations.")
            # return False


        return True

    def all_names_valid(self, df):
        def is_valid_name(name):
            parts = name.split()  # Split into words
            if len(parts) < 2:  # Check if there are at least two words
                # print(name)
                return False
            if any(len(part) == 1 for part in parts):  # Check if any part is a single letter
                return False
            return True

        df_valid = df[df['scholar_name'].notna() & (df['scholar_name'].str.strip() != "") & df['scholar_name'].apply(is_valid_name) & df['institute'].notna() & (df['institute'].str.strip() != "")]
        # Apply function and check if all names are valid
        return df_valid

    # def check_diff_ser(self,val1,val2):
    #     tolerance = 0.1  # 10% tolerance
    #     difference = abs(val1.values - val2.values) / val1.values  # Compute relative difference
    #     error_rows = val1[difference > tolerance]
    #     for index in error_rows.index:
    #         print(
    #             f"Error at row {index}")
    #     if len(error_rows) <= 1:
    #         return True
    #     else:
    #         return False


    # def check_diff(self,df1, df2):
    #     tolerance = 0.1  # 10% tolerance
    #     difference = abs(df1['Diff'] - df2['Diff']) / df1['Diff']  # Compute relative difference

        # Find rows where the difference exceeds 10%
        # error_rows = df1[difference > tolerance]

        # Print errors
        # for index in error_rows.index:
        #     print(
        #         f"Error at row {index}: Difference = {difference[index] * 100:.2f}%")
        # if len(error_rows) <= 1:
        #     return True
        # else:
        #     return False

    def check_dist_for_test(self, population1,population2):
        # sns.histplot(population1, kde=True, label="Population 1", color="blue", alpha=0.5)
        # sns.histplot(population2, kde=True, label="Population 2", color="red", alpha=0.5)
        # plt.legend()
        # plt.show()

        # Check normality using Shapiro-Wilk Test
        shapiro_p1 = stats.shapiro(population1)[1]
        shapiro_p2 = stats.shapiro(population2)[1]
        print(f"Shapiro-Wilk p-values: Population 1 = {shapiro_p1}, Population 2 = {shapiro_p2}")
        u_stat, p_value = stats.mannwhitneyu(population1, population2, alternative='two-sided')
        print(f"Mann-Whitney U test p-value: {p_value}")
        return p_value

    def pop_and_sample_stats(self, sample_df):
        sample_df.dropna(subset=['scholar_name'])
        sample_df.dropna(subset=['works_count'])
        sample_df.dropna(subset=['country_name'])
        sample_df.dropna(subset=['academic_age'])


        sample_df['works_count'] = pd.to_numeric(sample_df['works_count'], errors='coerce').fillna(0).astype(int)
        sample_df['cited_by_count'] = pd.to_numeric(sample_df['cited_by_count'], errors='coerce').fillna(0).astype(int)
        sample_df['mean_citations'] = pd.to_numeric(sample_df['mean_citations'], errors='coerce').fillna(0).astype(int)
        sample_df['academic_age'] = pd.to_numeric(sample_df['academic_age'], errors='coerce').fillna(0).astype(int)


        print('population size original-{}, sample - {}'.format(len(self.df), len(sample_df)))
        country_dist_orig = self. df['country_grouped'].value_counts(normalize=True)
        country_dist_sample= sample_df['country_grouped'].value_counts(normalize=True)

        print('country dist original-{}, sample - {}'.format(len(country_dist_orig),len(country_dist_sample)))

        gender_dist_orig=self.gender_dist(self.df)
        gender_dist_sample=self.gender_dist(sample_df)

        print('gender dist original-{}, sample - {}'.format(gender_dist_orig,gender_dist_sample))

        self.descriptive_stats_all(self.df)
        self.descriptive_stats_all(sample_df)

    def descriptive_stats_all(self, df):
        total_scholars = df.shape[0]

        # Number of different institutes and counts per institute
        num_institutes = df['institute'].nunique()
        scholars_per_institute = df['institute'].value_counts()

        # Number of different countries and counts per country
        num_countries = df['country_name'].nunique()
        scholars_per_country = df['country_name'].value_counts()

        # Counts per gender
        scholars_per_gender = df['Gender'].value_counts()

        # Print results
        print("Total number of scholars:", total_scholars)
        print("Number of different institutes:", num_institutes)
        print("Scholars per institute:")
        print(scholars_per_institute.head(10))
        print("Number of different countries:", num_countries)
        print("Scholars per country:")
        print(scholars_per_country.head(10))
        print("Scholars per gender:")
        print(scholars_per_gender)

        mean_values = df[['works_count', 'mean_citations', 'academic_age']].mean()
        std_values = df[['works_count',  'mean_citations', 'academic_age']].std()
        median_values = df[['works_count',  'mean_citations', 'academic_age']].median()

        print("Mean values:")
        print(mean_values)

        print("\nStandard Deviation values:")
        print(std_values)

        print("\nMedian values:")
        print(median_values)


if __name__ == '__main__':
            utils = Utils()
            genSample=GenSample()
            genSample.country_small_to_other()
            sample_df=utils.load_csv_data_to_df("sample_with_claude_full.csv")
            # genSample.pop_and_sample_stats(sample_df)
            genSample.verify_sample(sample_df)
            exit(0)
            '''
            found=False
            start=datetime.now()
            while (not found):
                sample_df=genSample.gen_sample()
                sample_df=genSample.all_names_valid(sample_df)
                print(len(sample_df))
                found=genSample.verify_sample(sample_df)

            utils.write_to_csv(sample_df,"sample.csv")
            end=datetime.now()
            print(start)
            print(end)
            '''
            genSample.bins_by_column('works_count', genSample.df)
            genSample.bins_by_column('works_count', sample_df)

            genSample.bins_by_column('cited_by_count', genSample.df)
            genSample.bins_by_column('cited_by_count', sample_df)

            # genSample.bins_by_column('h-index', genSample.df)
            # genSample.bins_by_column('h-index', sample_df)

            genSample.topics_dist_top_10(genSample.df)
            genSample.topics_dist_top_10(sample_df)

            genSample.gender_dist(genSample.df)
            genSample.gender_dist(sample_df)

            genSample.country_dist(genSample.df)
            genSample.country_dist(sample_df)


