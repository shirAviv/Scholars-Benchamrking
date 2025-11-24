import time
import os
import pandas as pd
import pyalex
from pyalex import Works, Authors, Sources, Institutions, Topics, Publishers, Funders
from pyalex import config
import json
from utils import Utils
# import gender_guesser.detector as gender
# import pygender3
from ucimlrepo import fetch_ucirepo
import numpy as np



class OpenAlex:

    def __init__(self):
        # self.df = utils.load_csv_data_to_df('scholars_data_clean_with_age.csv')
        self.df = utils.load_csv_data_to_df('sample_with_claude_full_peers_data_addition_with_age.csv')

        self.df['works_count'] = pd.to_numeric(self.df['works_count'], errors='coerce').fillna(0).astype(int)
        self.df['cited_by_count'] = pd.to_numeric(self.df['cited_by_count'], errors='coerce').fillna(0).astype(int)
        self.df['h-index'] = pd.to_numeric(self.df['h-index'], errors='coerce').fillna(0).astype(int)

        self.df = self.df.loc[self.df['works_count'] > 0]

        con_file = open("conf.json")
        config_file = json.load(con_file)
        con_file.close()
        pyalex.config.email = config_file['email']
        pyalex.config.max_retries = 2
        pyalex.config.retry_backoff_factor = 0.1
        pyalex.config.retry_http_codes = [429, 500, 503, 403]

        # self.gen_detect = gender.Detector()
        self.gender_by_name = fetch_ucirepo(id=591)
        self.X = self.gender_by_name.data.features
        self.y = self.gender_by_name.data.targets

    def extract_authors_data(self, scholars_list, df):

        count=0
        for row in scholars_list.iterrows():
            count+=1
            name = row[1]['scholar name'].replace('\"', '').strip()
            record=self.extract_author_data(name)
            df = df._append(record, ignore_index=True)
            if count%300==0:
                utils.write_to_csv(df, r'D:\scholars_data6.csv')

        return df

    def get_authors_data_by_id(self,id):
        for i in range(5):
            try:
                time.sleep(1)
                author_data = Works().filter(author={"id": id}).paginate(per_page=200)

            except:
                print('1')
                time.sleep(1)
        print(author_data)
    def extract_author_data(self, name):
        for i in range(5):
            try:
                time.sleep(1)
                author_data=Authors().search_filter(display_name=name).get()
                break
            except:
                time.sleep(1)

            # print(author_data)
        if author_data!=None and len(author_data)==0:
            return
        data=author_data[0]
        id=data['id'].split('/')[-1]
        if data['orcid']!=None:
            orcid=data['orcid'].split('/')[-1]
        else:
            orcid=None
        works_count=data['works_count']
        cited_by_count = data['cited_by_count']
        h_index=data['summary_stats']['h_index']
        institute=''
        if len(data['last_known_institutions'])>0:
            institute=data['last_known_institutions'][0]['display_name']

        topics_list=data['topics']
        topics=''
        count_topics=0
        for item in topics_list:

            topic_name=item['display_name']
            topic_count=item['count']
            topics=topics+topic_name+':'+str(topic_count)+';'
            count_topics += 1
            if count_topics>=25:
                break
        counts_by_year_list=author_data[0]['counts_by_year']
        counts_by_year = ''
        count_years=0
        for item in counts_by_year_list:
            year = item['year']
            year_works_count = item['works_count']
            year_cited_by_count = item['cited_by_count']
            counts_by_year=counts_by_year + str(year) + ':' + str(year_works_count) + ':'+str(year_cited_by_count)+';'
            count_years += 1
            if count_years >= 25:
                break
        record={'scholar_name':name.lower(), 'id':id, 'orcid':orcid,'works_count':works_count,'cited_by_count':cited_by_count, 'h-index':h_index,'institute':institute,'topics':topics, 'counts_by_year':counts_by_year}
        print(record)
        return record

    def extract_data_for_peers(self, df):
        claude_data= utils.load_csv_data_to_df('scholars_df_with_claude.csv')
        # openAlexData=utils.load_csv_data_to_df('BIU_scholars_peers_data.csv')

        peers_set=set()
        for row in claude_data.iterrows():
            name=row[1]['scholar name']
            for i in range(1,11):
                peer=row[1]['peer'+str(i)]
                peer_details=peer.split(';')
                if len(peer_details)!=2:
                    continue
                peer_name=peer_details[0].strip()
                peers_set.add(peer_name)
        # print(peers_set)
        print(len(peers_set))
        for peer in peers_set:
            # if not peer in set(openAlexData['name']):
                record=self.extract_author_data(peer)
                print(record)
                df = df._append(record, ignore_index=True)
        return df


    def merge_files(self):
        # scholars1 = utils.load_csv_data_to_df('scholars_data1.csv')
        # scholars2 = utils.load_csv_data_to_df('scholars_data2.csv')
        # scholars3 = utils.load_csv_data_to_df('scholars_data3.csv')
        # scholars4 = utils.load_csv_data_to_df('scholars_data4.csv')
        # scholars5 = utils.load_csv_data_to_df('scholars_data5.csv')
        # df=pd.merge(scholars2, scholars3, how="outer")
        df = utils.load_csv_data_to_df('scholars_data.csv')
        df.drop_duplicates(subset='name', inplace=True)
        df.dropna(subset='name')
        print(len(df))
        utils.write_to_csv(df,'scholars_data_clean.csv')

    def get_gender(self, full_name, conf = 0.05):

        name_parts = full_name.split()
        first_name=name_parts[0].capitalize()  # Extract first name
        print(name_parts)
        name = first_name.lower()

        # Find the row in the dataframe where 'Name' column matches the given name
        names = self.X[(self.X['Name'].str.lower() == name)]
        males = 1
        females = 1
        for row_index, row in names.iterrows():
            if row["Gender"] == "M":
                males = int(row["Count"])
            if row["Gender"] == "F":
                females = int(row["Count"])
        probability = males / (males + females)

        if not names.empty:
            if probability > 1 - conf:
                return pd.Series(["M", probability])
            elif probability < conf:
                return pd.Series(["F", probability])
            else:
                return pd.Series(["N", probability])
        else:
            return pd.Series(["N", -1])  # or handle the case where the name is not found

        # try:
        #     gender=  self.gen_detect.get_gender(first_name, country.lower())
        # except:
        #     gender = self.gen_detect.get_gender(first_name)
        # if gender=='andy':
        #     print('gender is '+gender)
        # return gender

    def get_genders(self):
        print(len(self.df))
        # Apply the function to the DataFrame
        self.df[['Gender','probability']] = self.df.apply(lambda x: self.get_gender(x.scholar_name), axis=1)

        print(self.df)
        # Count the number of unique values in the 'Gender' column
        gender_counts = self.df['Gender'].value_counts()

        # Print the counts for each gender category
        print(gender_counts)

        # Count the total number of unique gender values
        unique_gender_count = self.df['Gender'].nunique()
        print(f"Total unique gender values: {unique_gender_count}")
        utils.write_to_csv(self.df,'sample_with_claude_full_peers_data_addition_with_age.csv')


    def get_countries(self):
        obj_path = os.path.join(utils.path, "ror-data/v1.59-2025-01-23-ror-data.json")

        ror_data = pd.read_json(obj_path)

        # Extract relevant fields (organization name and country)
        # ror_df = pd.json_normalize(ror_data['items'])
        ror_data['country_name'] = ror_data['country'].apply(lambda x: x.get('country_name'))


        # Example DataFrame with affiliations
        df=utils.load_csv_data_to_df('sample_with_claude_full_peers_data_addition_with_age.csv')

        # Merge affiliation DataFrame with ROR dataset
        df = df.merge(ror_data, left_on='institute', right_on='name', how='left')

        # Fill unmatched affiliations with "Unknown"
        df['country_name'] = df['country_name'].fillna('Unknown')

        # print(df[['institute', 'country_name']])
        print(df['country_name'].value_counts())
        unknown_count = (df['country_name'] == "Unknown").sum()
        print(unknown_count)
        utils.write_to_csv(df,'sample_with_claude_full_peers_data_addition_with_age.csv')

    def get_academic_start_years(self):
        count=0
        no_match=set()
        print(len(self.df))
        # self.df['academic_start_year']=0
        # Apply the function to the DataFrame
        # self.df['academic_start_year'] = self.df.apply(lambda x: self.get_academic_start_year(x.id), axis=1)

        for row in self.df.iterrows():
            # if (row[1]['academic_start_year']>0):
            #     continue
            count+=1
            if count%50==0:
                utils.write_to_csv(self.df, 'sample_with_claude_full_peers_data_addition_with_age.csv')
            orig_name=row[1]['scholar_name']
            id=row[1]['id']
            print(orig_name)
            start_year=self.get_academic_start_year(id)
            self.df.loc[self.df['scholar_name']==orig_name,'academic_start_year']=start_year

        # Count the number of unique values in the 'academic_start_year' column
        start_year_counts = self.df['academic_start_year'].value_counts()

        # Print the counts for each academic_start_year category
        print(start_year_counts)

        # Count the total number of unique gender values
        unique_start_year_count = self.df['academic_start_year'].nunique()
        print(f"Total unique start year values: {unique_start_year_count}")
        utils.write_to_csv(self.df, 'sample_with_claude_full_peers_data_addition_with_age.csv')

    def get_academic_start_year(self, scholar_id):
        academic_start_year=2025
        for i in range(5):
            try:
                time.sleep(1)
                author_data=Works().filter(author={"id": scholar_id}).paginate(per_page=200)
                for page in author_data:
                    # print(len(page))
                    for paper in page:
                        pub_year=paper['publication_year']
                        if pub_year<academic_start_year:
                            academic_start_year=pub_year
                break
            except:
                time.sleep(1)
        print(academic_start_year)
        return academic_start_year


    def get_academic_end_years(self):
        self.df = utils.load_csv_data_to_df('sample_with_claude_full_peers_data_addition_with_age.csv')
        # df_peers['academic_start_year'] = pd.to_numeric(df_peers['academic_start_year'], errors='coerce').fillna(
        #     0).astype(int)
        # df_peers = df_peers.dropna(subset=['academic_start_year'])
        self.df['academic_end_year'] = self.df.apply(lambda x: self.get_end_year(x.counts_by_year), axis=1)
        utils.write_to_csv(self.df, 'sample_with_claude_full_peers_data_addition_with_age.csv')


    def get_end_year(self, year_counts):
        years = year_counts.split(';')
        for year in years:
            data=year.split(':')
            if len(data)>1:
                if int(data[1])>0:
                    return int(data[0].strip())
        return None


    def get_missing_peers_from_openAlex(self):
        claude_data = utils.load_csv_data_to_df('sample_with_claude_full.csv')
        count=0
        sample_count=0
        peers_set = set()
        openAlex_df = pd.DataFrame(
            columns=['scholar_name', 'id', 'orcid', 'works_count', 'cited_by_count', 'h-index', 'institute', 'topics',
                     'counts_by_year'])
        for row in claude_data.iterrows():
            sample_count+=1
            if sample_count%10==0:
                utils.write_to_csv(openAlex_df, 'sample_with_claude_full_peers_data_addition.csv')
            print('peer count {}'.format(sample_count))
            for i in range(1, 11):
                peer = row[1]['peer' + str(i)]
                peer_details = peer.split(';')
                if len(peer_details) < 2:
                    continue
                peer_name = peer_details[0].strip()
                name_data_peer=self.df.loc[self.df['scholar_name']==peer_name.lower()]
                if len(name_data_peer)==0:
                    count += 1
                    record = self.extract_author_data(peer_name)
                    # print(record)
                    openAlex_df = openAlex_df._append(record, ignore_index=True)
                    peers_set.add(peer_name)
                    print(str(count)+' '+peer_name)
        print(len(peers_set))
        # utils.write_to_csv(openAlex_df,'sample_peers_data_addition.csv')
        utils.write_to_csv(openAlex_df,'sample_with_claude_full_peers_data_addition.csv')



if __name__ == '__main__':
            utils = Utils()
            openAlex = OpenAlex()
            # openAlex.get_missing_peers_from_openAlex()
            # df=openAlex.extract_author_data('Ido Dagan')
            # print(df)
            # openAlex.get_academic_start_years()
            openAlex.get_academic_end_years()
            # openAlex.get_countries()
            # openAlex.get_genders()
            # openAlex.merge_files()
            # df=pd.DataFrame(columns=['name','id','orcid','works_count','cited_by_count','h-index','institute','topics','counts_by_year'])
            # df=openAlex.extract_data_for_peers(df)
            # utils.write_to_csv(df,'BIU_scholars_peers_data_addition.csv')

            # exit(0)
            # scholars_list = utils.load_csv_data_to_df('scholars_list.csv')
            # scholars_list=set(scholars_list['scholar name'])
            # df_full = utils.load_csv_data_to_df('scholars_data_clean.csv')
            # scholar_names=set(df_full['name'])
            # scholars_list_to_update=scholars_list.difference(scholar_names)


            # df=pd.DataFrame(columns=['name','id','orcid','works_count','cited_by_count','h-index','institute','topics','counts_by_year'])
            # df=openAlex.extract_authors_data(scholars_list_to_update,df)
            # utils.write_to_csv(df,r'D:\scholars_data.csv')
