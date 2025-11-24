from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import country_converter as coco
import numpy as np


from utils import Utils
class Model:
    def __init__(self):
        print('model')
        # self.df = utils.load_csv_data_to_df('scholars_data_clean.csv')
        # self.df.drop_duplicates(subset=['id'], inplace=True)
        # self.df.dropna(subset=['id'], inplace=True)
        # self.df['academic_end_year'] = self.df.apply(lambda x: self.get_end_year(x.counts_by_year), axis=1)
        # self.df['works_count'] = pd.to_numeric(self.df['works_count'], errors='coerce').fillna(0).astype(int)
        # self.df['cited_by_count'] = pd.to_numeric(self.df['cited_by_count'], errors='coerce').fillna(0).astype(int)
        # self.df['h-index'] = pd.to_numeric(self.df['h-index'], errors='coerce').fillna(0).astype(int)
        # self.df['academic_end_year'] = pd.to_numeric(self.df['academic_end_year'], errors='coerce').fillna(0).astype(int)

        # self.df = self.df.loc[self.df['works_count'] > 0]
        # self.df = self.df.loc[self.df['h-index'] > 0]


        # self.df=self.df[['scholar_name','id','works_count','cited_by_count','h-index', 'institute','country_name', 'topics','Gender','academic_start_year', 'academic_end_year']]

    def get_end_year(self, year_counts):
        years = year_counts.split(';')
        for year in years:
            data=year.split(':')
            if len(data)>1:
                if int(data[1])>0:
                    return int(data[0].strip())
        return None

    def add_minmax_normalized_columns(self, columns):
        df_norm = self.df.copy()
        for col in columns:
            min_val = df_norm[col].min()
            max_val = df_norm[col].max()
            df_norm[f"{col}_normalized"] = (df_norm[col] - min_val) / (max_val - min_val)
        return df_norm


    def academic_end_year_reg_model(self):
        # utils.path = r'C:\Users\shira\OneDrive - Bar Ilan University\research\scholars_benchmarking\analysis\model'
        df = utils.load_csv_data_to_df('scholars_data_clean_with_norm.csv')
        country_counts = df['country_name'].value_counts()
        df['country_name'] = df['country_name'].apply(lambda x: x if country_counts[x] >= 5 else "Unknown")

        df['academic_end_year'] = pd.to_numeric(df['academic_end_year'], errors='coerce').fillna(2025).astype(
            int)
        df['academic_end_year']=df['academic_end_year'].apply(lambda x: x if x!=0 else 2025)

        # df['continent'] = df['continent'].apply(lambda x: x if x != 'not found' else "Unknown")

        gender_dummies = pd.get_dummies(df['Gender'], prefix='Gender', drop_first=True)

        # Append these dummy variables to the original DataFrame
        df = pd.concat([df, gender_dummies], axis=1)

        #  done once, get continent
        # df['continent'] = coco.convert(names=df['country_name'], to='continent')
        # utils.write_to_csv(df,'scholars_data_clean_with_norm.csv')

        # 2. Split the DataFrame:
        #    - training data: rows with an existing academic_start_year
        #    - prediction data: rows with missing academic_start_year
        train_df = df[df['academic_end_year']<2025].copy()
        predict_df = df[df['academic_end_year']==2025].copy()


        # 3. One-hot encode the continent column for both datasets
        # train_df = pd.get_dummies(train_df, columns=['continent'], drop_first=True)
        # predict_df = pd.get_dummies(predict_df, columns=['continent'], drop_first=True)


        train_df = pd.get_dummies(train_df, columns=['country_name'], drop_first=True)
        predict_df = pd.get_dummies(predict_df, columns=['country_name'], drop_first=True)

        train_cols = set(train_df.columns)
        predict_cols = set(predict_df.columns)
        missing_in_predict = train_cols - predict_cols
        for col in missing_in_predict:
            if col.startswith("country_name_"):
                predict_df[col] = 0
        missing_in_train = predict_cols - train_cols
        for col in missing_in_train:
            if col.startswith("country_name_"):
                train_df[col] = 0

        feature_cols = ['cited_by_count_normalized', 'works_count_normalized', 'h-index_normalized']
        feature_cols = feature_cols + [col for col in train_df.columns if col.startswith("country_name_")]
        feature_cols = feature_cols + [col for col in train_df.columns if col.startswith('Gender_')]
        print(len(feature_cols))
        # 5. Prepare data for regression:
        #    Use rows with academic_start_year as training data.
        X = train_df[feature_cols]
        y = train_df['academic_end_year']

        mean_academic_end_year = y.mean()
        print("Mean academic_end_year:", mean_academic_end_year)

        # Optionally split training data into train/validation sets
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        # Build a linear regression model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Evaluate on validation set
        y_pred_val = model.predict(X_val)
        mse = mean_squared_error(y_val, y_pred_val)
        print("Validation MSE:", mse)

        # 6. Predict missing academic_start_year for the predict_df
        X_predict = predict_df[feature_cols]
        predicted_academic_end_year = model.predict(X_predict)

        predict_df['predicted_academic_end_year'] = predicted_academic_end_year

        predicted_years_int = np.round(predict_df['predicted_academic_end_year']).astype(int)

        # Update the original df for the rows with missing academic_start_year values
        df.loc[predict_df.index, 'academic_end_year'] = predicted_years_int

        # df.loc[predict_df.index, 'academic_end_year'] = predicted_academic_end_year



        utils.write_to_csv(df,'scholars_data_clean_with_end_year.csv')



        # Display predictions
        # print(predict_df[['predicted_academic_end_year']])

    def academic_start_year_reg_model(self):
        utils.path = r'C:\Users\shira\OneDrive - Bar Ilan University\research\scholars_benchmarking\analysis\model'
        df = utils.load_csv_data_to_df('scholars_data_clean_with_end_year.csv')
        country_counts = df['country_name'].value_counts()
        df['country_name'] = df['country_name'].apply(lambda x: x if country_counts[x] >= 5 else "Unknown")

        df['academic_start_year'] = pd.to_numeric(df['academic_start_year'], errors='coerce').fillna(2025).astype(
            int)

        # df['continent'] = df['continent'].apply(lambda x: x if x != 'not found' else "Unknown")

        gender_dummies = pd.get_dummies(df['Gender'], prefix='Gender', drop_first=True)

        # Append these dummy variables to the original DataFrame
        df = pd.concat([df, gender_dummies], axis=1)

        #  done once, get continent
        # df['continent'] = coco.convert(names=df['country_name'], to='continent')
        # utils.write_to_csv(df,'scholars_data_clean_with_norm.csv')

        # 2. Split the DataFrame:
        #    - training data: rows with an existing academic_start_year
        #    - prediction data: rows with missing academic_start_year
        train_df = df[df['academic_start_year']<2025].copy()
        predict_df = df[df['academic_start_year']==2025].copy()


        # 3. One-hot encode the continent column for both datasets
        # train_df = pd.get_dummies(train_df, columns=['continent'], drop_first=True)
        # predict_df = pd.get_dummies(predict_df, columns=['continent'], drop_first=True)


        train_df = pd.get_dummies(train_df, columns=['country_name'], drop_first=True)
        predict_df = pd.get_dummies(predict_df, columns=['country_name'], drop_first=True)

        train_cols = set(train_df.columns)
        predict_cols = set(predict_df.columns)
        missing_in_predict = train_cols - predict_cols
        for col in missing_in_predict:
            if col.startswith("country_name_"):
                predict_df[col] = 0
        missing_in_train = predict_cols - train_cols
        for col in missing_in_train:
            if col.startswith("country_name_"):
                train_df[col] = 0

        feature_cols = ['cited_by_count_normalized', 'works_count_normalized', 'h-index_normalized']
        feature_cols = feature_cols + [col for col in train_df.columns if col.startswith("country_name_")]
        feature_cols = feature_cols + [col for col in train_df.columns if col.startswith('Gender_')]
        print(len(feature_cols))
        # 5. Prepare data for regression:
        #    Use rows with academic_start_year as training data.
        X = train_df[feature_cols]
        y = train_df['academic_start_year']

        mean_academic_start_year = y.mean()
        print("Mean academic_start_year:", mean_academic_start_year)

        # Optionally split training data into train/validation sets
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        # Build a linear regression model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Evaluate on validation set
        y_pred_val = model.predict(X_val)
        mse = mean_squared_error(y_val, y_pred_val)
        print("Validation MSE:", mse)

        # 6. Predict missing academic_start_year for the predict_df
        X_predict = predict_df[feature_cols]
        predicted_academic_start_year = model.predict(X_predict)



        predict_df['predicted_academic_start_year'] = predicted_academic_start_year

        # Display predictions

        predicted_years_int = np.round(predict_df['predicted_academic_start_year']).astype(int)

        # Update the original df for the rows with missing academic_start_year values
        df.loc[predict_df.index, 'academic_start_year'] = predicted_years_int

        # df.loc[predict_df.index, 'academic_end_year'] = predicted_academic_end_year

        df = df.dropna(subset=['academic_end_year'])
        df['academic_age'] = df['academic_end_year'] - df['academic_start_year']
        df=df[df['academic_age']>0]
        min_val = df['academic_age'].min()
        max_val = df['academic_age'].max()
        df[f"academic_age_normalized"] = (df['academic_age'] - min_val) / (max_val - min_val)

        utils.write_to_csv(df, 'scholars_data_clean_with_age.csv')

    def create_scholars_vectors_and_sim(self):
        df = utils.load_csv_data_to_df('scholars_data_clean_with_age.csv')

        df['clean_topics'] = df['topics'].apply(self.extract_topics)

        df['topics_list'] = df['clean_topics'].fillna('').apply(lambda x: [t.strip() for t in x.split(',') if t.strip()])

        # mlb = MultiLabelBinarizer()
        # topics_dummies = pd.DataFrame(mlb.fit_transform(df['topics_list']),
        #                               columns=[f"topic_{t}" for t in mlb.classes_],
        #                               index=df.index)
        # numeric_cols = df[['h-index_normalized', 'works_count_normalized',
        #                    'cited_by_count_normalized', 'academic_age_normalized']]
        numeric_cols = df[['academic_age_normalized']]

        scholars_ids_cols=df[['scholar_name','id']]
        # country_dummies = pd.get_dummies(df['country_name'], prefix='country')
        # institution_dummies = pd.get_dummies(df['institute'], prefix='inst')

        # Create binary indicator: 1 if gender is F or M, 0 if N
        # df['gender_exists'] = df['Gender'].apply(lambda x: 1 if x in ['F', 'M'] else 0)

        # Create dummy features for female and male
        # df['gender_F'] = df['Gender'].apply(lambda x: 1 if x == 'F' else 0)
        # df['gender_M'] = df['Gender'].apply(lambda x: 1 if x == 'M' else 0)

        # gender_cols=df[['gender_exists','gender_M','gender_F']]

        features = pd.concat([scholars_ids_cols,numeric_cols], axis=1)


        # Now each row of 'features' is the vector representation for one scholar.

        scholars_df = utils.load_csv_data_to_df('sample_with_claude.csv')
        scholars_df = scholars_df.dropna(subset=['id'])
        scholars_df = scholars_df[scholars_df['id'].str.strip() != '']

        subset_ids = scholars_df['id']
        peer_columns = ['peer1', 'peer2', 'peer3', 'peer4', 'peer5', 'peer6', 'peer7', 'peer8', 'peer9',
                        'peer10']  # extend this list as needed

        for col in peer_columns:
            scholars_df[col] = scholars_df[col].str.split(';').str[0].str.strip().str.lower()


        # to the full population. For each query scholar, we add the country_match feature accordingly.
        rankings = {}
        rankings_peers ={}


        for query_id in subset_ids:

            if not df['id'].isin([query_id]).any():
                print('missing from full df {}'.format(query_id))
                continue
            print(query_id)
            subset_peers = scholars_df.loc[scholars_df['id'] == query_id, peer_columns]
            subset_peers_ids = df[df['scholar_name'].isin(subset_peers.values[0])]['id']
            # print('for id : {}'.format(query_id))
            # print(subset_peers_ids.values)

            # Add the country_match feature relative to the query scholar.
            features_aug = self.add_country_match_feature(features, df, query_id)
            # features_aug = self.add_institute_match_feature(features_aug, df, query_id)
            features_aug = self.add_topic_match_features(features_aug,df, query_id)
            features_aug = self.add_gender_custom_feature(features_aug,df,query_id)


            feature_cols = [col for col in features_aug.columns if col != 'id' and col!='scholar_name']
            # print('feature cols')
            # print(feature_cols)
            # print("Feature matrix:")
            # print(features_aug)

            query_vector = features_aug.loc[features_aug['id'] == query_id, feature_cols].values
            # Compute cosine similarity between the query vector and all rows.
            sims = cosine_similarity(query_vector, features_aug[feature_cols]).flatten()

            # Create a DataFrame with IDs and similarity scores.
            sim_df = pd.DataFrame({
                'id': features_aug['id'],
                'cosine_similarity': sims
            })
            # Exclude the query scholar itself from the ranking.
            sim_df = sim_df[sim_df['id'] != query_id]
            # Rank scholars by descending cosine similarity
            sim_df = sim_df.sort_values(by='cosine_similarity', ascending=False)
            sim_df=sim_df.reset_index(drop=True)
            # claude_peers_rank=
            claude_peers_rank = sim_df[sim_df['id'].isin(subset_peers_ids.values)]
            # print('claude ranks')
            # print(claude_peers_rank)
            rankings_peers[query_id]=claude_peers_rank
            rankings[query_id] = sim_df[0:30]['id']

        # Example: Print ranking for each query scholar
        for scholar, sim_df in rankings.items():
            print(f"Ranked similar scholars for {scholar}:")
            print(sim_df)
            print()

        model_ranks_df = pd.DataFrame.from_dict(rankings, orient='index').reset_index()

        # Rename the 'index' column to 'id'
        model_ranks_df = model_ranks_df.rename(columns={'index': 'id'})

        # Rename the author columns to '1' through '10'
        # The DataFrame now has 11 columns: 'id' and then columns 0..9.
        model_ranks_df.columns = ['id'] + [str(i) for i in range(1, model_ranks_df.shape[1])]
        utils.write_to_csv(pd.DataFrame(model_ranks_df),'model_rankings_with_scholar_topics_no_affil.csv')

        # for scholar, sim_df in rankings_peers.items():
        #     print(f"Ranked claude scholars for {scholar}:")
        #     print(sim_df[0:10])
        #     print()

    def add_gender_custom_feature(self, features_df, df_original, query_id):
        """
        For a given query scholar (identified by query_id), add a new feature column 'gender_custom'
        to features_df. For each scholar, 'gender_custom' is:
          - 1 if both the query scholar and the candidate scholar have known gender (F or M)
            and they match.
          - 0 if both have known gender and they differ.
          - 0.5 if at least one of the genders is unknown.
        """
        # Get the query scholar's gender from the original DataFrame.
        query_gender = df_original.loc[df_original['id'] == query_id, 'Gender'].iloc[0]

        def gender_similarity(candidate_gender, candidate_id):
            # If candidate is the query scholar, always return 1.
            if candidate_id == query_id:
                return 1
            # If query gender is known (F or M)
            if query_gender in ['F', 'M']:
                if candidate_gender in ['F', 'M']:
                    return 1 if candidate_gender == query_gender else 0
                else:  # candidate_gender is unknown ("N")
                    return 0.5
            # If query gender is unknown ("N")
            else:  # query_gender == "N"
                return 0.5

        # Create a copy of features_df so as not to modify the original
        features_aug = features_df.copy()
        # Apply the gender similarity function using the original df's gender column.
        features_aug['gender_custom'] = df_original.apply(lambda row: gender_similarity(row['Gender'], row['id']),
                                                          axis=1)
        return features_aug

    # Function to add the "country_match" feature for a given query scholar
    def add_country_match_feature(self, features_df, df_original, query_id):
        # Get the query scholar's country from the original df
        query_country = df_original.loc[df_original['id'] == query_id, 'country_name'].iloc[0]
        # Create a copy of the features DataFrame
        features_aug = features_df.copy()
        # For each row in the original df, set the country_match to 1 if country matches the query, else 0.
        features_aug['country_match'] = df_original['country_name'].apply(
            lambda x: 1 if x == query_country else 0
        )
        return features_aug

    def add_institute_match_feature(self, features_df, df_original, query_id):
        # Get the query scholar's country from the original df
        query_inst = df_original.loc[df_original['id'] == query_id, 'institute'].iloc[0]
        # Create a copy of the features DataFrame
        features_aug = features_df.copy()
        # For each row in the original df, set the country_match to 1 if country matches the query, else 0.
        features_aug['inst_match'] = df_original['institute'].apply(
            lambda x: 1 if x == query_inst else 0
        )
        return features_aug

    def add_topic_match_features(self,features_df, df_original, query_id):
        """
        For a given query scholar (identified by query_id), add one feature column per topic in his topics_list.
        Each such column (named "match_<topic>") will be 1 for a target scholar if his topics_list contains that topic,
        and 0 otherwise.
        """
        # Get the query scholar's topics list
        query_topics = df_original.loc[df_original['id'] == query_id, 'topics_list']
        if query_topics.empty:
            raise ValueError(f"Query scholar ID {query_id} not found in the DataFrame.")
        query_topics = set(query_topics.iloc[0])

        # Define a function to compute Jaccard similarity between query_topics and a given scholar's topics.
        def jaccard_similarity(topics):
            topics_set = set(topics)
            union = query_topics.union(topics_set)
            if not union:
                return 0  # Avoid division by zero, though this case should not occur if topics exist.
            return len(query_topics.intersection(topics_set)) / len(union)

        # Apply the function to compute the feature for each scholar.
        features_df = features_df.copy()
        features_df['topic_jaccard'] = df_original['topics_list'].apply(jaccard_similarity)

        return features_df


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

    def verify_data(self):
        self.df['academic_start_year']=2025
        self.df['i10']=-1
        self.df['most_citations']=-1
        print(len(self.df))
        df = utils.load_csv_data_to_df('sample_scholars_and_peers_data_clean.csv')
        print(len(df))
        df_combined = pd.concat([self.df, df], ignore_index=True)
        print(len(df_combined))
        df_combined.drop_duplicates(keep='last', subset=['id'], inplace=True)
        print(len(df_combined))
        for i in range (1,11):
            file_name='full'+str(i)+'_with_i10.csv' #full1_with_i10
            utils.path = r'C:\Users\shira\OneDrive - Bar Ilan University\research\scholars_benchmarking\analysis\i10_and_more'
            df_with_academic_start_year=utils.load_csv_data_to_df(file_name)
            df_with_academic_start_year=df_with_academic_start_year.loc[df_with_academic_start_year['academic_start_year']<2025]
            df_combined = pd.concat([df_combined, df_with_academic_start_year], ignore_index=True)
            print(file_name)
            print(len(df_combined))
            df_combined.drop_duplicates(keep='last', subset=['id'], inplace=True)
        for i in range (1,4):
            file_name='full'+str(i)+'_with_i10_more.csv' #full1_with_i10_more
            utils.path = r'C:\Users\shira\OneDrive - Bar Ilan University\research\scholars_benchmarking\analysis\i10_and_more'
            df_with_academic_start_year=utils.load_csv_data_to_df(file_name)
            df_with_academic_start_year=df_with_academic_start_year.loc[df_with_academic_start_year['academic_start_year']<2025]
            df_combined = pd.concat([df_combined, df_with_academic_start_year], ignore_index=True)
            print(file_name)
            print(len(df_combined))
            df_combined.drop_duplicates(keep='last', subset=['id'], inplace=True)
            print(len(df_combined))
        utils.path = r'C:\Users\shira\OneDrive - Bar Ilan University\research\scholars_benchmarking\analysis\model'
        utils.write_to_csv(df_combined, 'scholars_data_clean.csv')
        df_combined.to_csv('scholars_data_clean.csv', index=False)


    def create_model_sample_file_for_analysis(self):
        df_sample = utils.load_csv_data_to_df('sample_with_claude.csv')
        df_model = utils.load_csv_data_to_df('model_rankings_with_scholar_topics_no_affil.csv')

        sample_cols = ["id", "scholar_name", "institute", "country_name", "works_count", "cited_by_count", "h-index",
                      "topics", "Gender"]
        df_sample_sub = df_sample[sample_cols].copy()

        # Specify the columns to keep from df_sample (the id and the 10 peer columns)
        peer_cols = ["id"] + [str(i) for i in range(1, 11)]
        df_model_sub = df_model[peer_cols].copy()

        # Rename the peer columns from "1", "2", ... "10" to "peer1", "peer2", ... "peer10"
        rename_dict = {str(i): f"peer{i}" for i in range(1, 11)}
        df_model_sub = df_model_sub.rename(columns=rename_dict)

        # Merge the two DataFrames on the "id" column using a left join
        new_df = pd.merge(df_sample_sub,df_model_sub, on="id", how="left")
        pd.set_option('display.max_columns', None)

        print(new_df.head(20))

        utils.write_to_csv(new_df,'sample_with_model_no_affil.csv')

    def create_model_scholars_and_peers_file_for_analysis(self):
        df_model = utils.load_csv_data_to_df('model_rankings_with_scholar_topics_no_affil.csv')
        df_all= utils.load_csv_data_to_df('scholars_data_clean.csv')

        peer_cols = ["id"] + [str(i) for i in range(1, 11)]
        df_ids = df_model[peer_cols].copy()

        # Flatten the IDs into a single array and extract unique values.
        all_ids = pd.unique(df_ids.values.ravel())

        # Remove any NaN values (if present)
        all_ids = [id_ for id_ in all_ids if pd.notnull(id_)]

        # Now, filter df_all to only include rows with an id in all_ids.
        df_scholars_and_peers = df_all[df_all["id"].isin(all_ids)].copy()

        pd.set_option('display.max_columns', None)

        print(df_scholars_and_peers.head())

        utils.write_to_csv(df_scholars_and_peers,'model_sample_scholars_and_peers_data_clean_no_affil.csv')

    def merge_academic_age_to_data(self):
        df_all= utils.load_csv_data_to_df('scholars_data_clean_with_age.csv')
        df_peers = utils.load_csv_data_to_df('model_sample_scholars_and_peers_data_clean_no_affil.csv')
        df_peers = df_peers.merge(df_all[['id', 'academic_age']], on='id', how='left')
        utils.write_to_csv(df_peers,'model_sample_scholars_and_peers_data_clean_no_affil1.csv')



if __name__ == '__main__':
        utils = Utils()
        model=Model()
        # model.merge_academic_age_to_data()
        # model.verify_data()

        # df_with_norm = model.add_minmax_normalized_columns(["h-index", "cited_by_count", "works_count"])
        # utils.write_to_csv(df_with_norm, 'scholars_data_clean_with_norm.csv')
        # model.academic_end_year_reg_model()
        # model.academic_start_year_reg_model()
        # model.create_scholars_vectors_and_sim()
        # model.create_model_sample_file_for_analysis()
        # model.create_model_scholars_and_peers_file_for_analysis()
