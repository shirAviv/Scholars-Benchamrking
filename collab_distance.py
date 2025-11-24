import time

import numpy as np
import requests
from bs4 import BeautifulSoup
from utils import Utils
import pandas as pd


class CollabDistance:
    url = "https://www.csauthors.net/distance"
    def get_collaboration_distance(self,author1, author2):


        # Prepare the payload with author names
        # payload = {
        #     "author1": author1,
        #     "author2": author2
        # }
        full_url=self.url+'/'+author1+'/'+author2
        done=False
        while not done:
            # Perform the GET request with the payload
            try:
                response = requests.get(full_url)
                done=True
                if response.status_code != 200:
                    print(f"Error: Unable to fetch data. Status code: {response.status_code} for {author1} and {author2}")
                    return None
            except:
                print(f"Error: Unable to fetch data for {author1} and {author2}, retrying")
                time.sleep(2)

        # Parse the HTML response
        soup = BeautifulSoup(response.text, 'html.parser')

        # Find the collaboration distance in the response
        result = soup.find('div', id='path-distance')  # Update this based on the actual structure of the site

        if result:
            return int(result.text.strip().split('=')[1].strip())
        else:
            print("Error: Unable to find the collaboration distance in the response.")
            return None

    def claude_iterate_peers(self):
        # claude_data = utils.load_csv_data_to_df('scholars_df_with_claude.csv')
        claude_data = utils.load_csv_data_to_df('sample_with_claude_complete.csv')


        # openAlexData=utils.load_csv_data_to_df('BIU_scholars_peers_data.csv')

        for row in claude_data.iterrows():
            name, count, minimum, maximum, average=self.iterate_peers_for_scholar(row)
            row_index = claude_data.index[claude_data['scholar_name'] == name].tolist()
            if not row_index:
                print(f"Error: No row found where {'scholar name'} equals {name}.")
                continue

            row_index = row_index[0]  # Assume only one match

            updates = [('count', count), ('minimum', minimum), ('maximum', maximum), ('average', average)]
            for column, value in updates:
                if column not in claude_data.columns:
                    claude_data[column] = None  # Add the new column with default None values
                claude_data.at[row_index, column] = value
            utils.write_to_csv(claude_data,'scholars_df_claude_collab_distance_complete.csv')

    def model_iterate_peers(self):

        df_model = utils.load_csv_data_to_df('sample_with_model_no_affil.csv')
        df_model=df_model.rename(columns={'scholar_name':'name'})
        df_peers = utils.load_csv_data_to_df('model_sample_scholars_and_peers_data_clean_no_affil.csv')

        id_to_name = df_peers[['id', 'scholar_name']].drop_duplicates().set_index('id')['scholar_name'].to_dict()

        df_main = pd.merge(df_model, df_peers[['id', 'scholar_name']], on='id', how='left')
        # df_main = df_main.rename(columns={'scholar_name': 'scholar_name_main'})

        # Step 3: For each peer column in df_model (columns "1" to "10"),
        # create a new column (peer1, peer2, …, peer10) by mapping the peer id to the scholar name.
        for i in range(1, 11):
            # col_peer_id = str(i)  # original column name holding peer id
            col_peer_name = f"peer{i}"  # desired new column name
            df_main[col_peer_name] = df_main[col_peer_name].map(id_to_name)

        model_data = df_main.drop(columns={'name','institute','country_name','works_count','cited_by_count','h-index','Gender','topics'})

        model_data.dropna()
        for row in model_data.iterrows():
            name, count, minimum, maximum, average=self.iterate_peers_for_scholar(row)
            row_index = model_data.index[model_data['scholar_name'] == name].tolist()
            if not row_index:
                print(f"Error: No row found where {'scholar name'} equals {name}.")
                continue

            row_index = row_index[0]  # Assume only one match

            updates = [('count', count), ('minimum', minimum), ('maximum', maximum), ('average', average)]
            for column, value in updates:
                if column not in model_data.columns:
                    model_data[column] = None  # Add the new column with default None values
                model_data.at[row_index, column] = value
            utils.write_to_csv(model_data,'scholars_df_model_collab_distance_no_affil.csv')


    def random_iterate_peers(self):

        df_model = utils.load_csv_data_to_df('sample_with_random.csv')
        df_model=df_model.rename(columns={'scholar_name':'name'})
        df_peers = utils.load_csv_data_to_df('random_sample_scholars_and_peers_data_clean.csv')

        # id_to_name = df_peers[['id', 'scholar_name']].drop_duplicates().set_index('id')['scholar_name'].to_dict()

        df_main = pd.merge(df_model, df_peers[['id', 'scholar_name']], on='id', how='left')
        # df_main = df_main.rename(columns={'scholar_name': 'scholar_name_main'})

        # Step 3: For each peer column in df_model (columns "1" to "10"),
        # create a new column (peer1, peer2, …, peer10) by mapping the peer id to the scholar name.
        # for i in range(1, 11):
        #     col_peer_id = str(i)  # original column name holding peer id
            # col_peer_name = f"peer{i}"  # desired new column name
            # df_main[col_peer_name] = df_main[col_peer_name].map(id_to_name)

        data = df_main.drop(columns={'institute','country_name','works_count','cited_by_count','h-index','Gender','topics'})
        # data=data.rename(columns={'name':'scholar_name'})
        data.dropna()
        for row in data.iterrows():
            name, count, minimum, maximum, average=self.iterate_peers_for_scholar(row)
            row_index = data.index[data['scholar_name'] == name].tolist()
            if not row_index:
                print(f"Error: No row found where {'scholar name'} equals {name}.")
                continue

            row_index = row_index[0]  # Assume only one match

            updates = [('count', count), ('minimum', minimum), ('maximum', maximum), ('average', average)]
            for column, value in updates:
                if column not in data.columns:
                    data[column] = None  # Add the new column with default None values
                data.at[row_index, column] = value
            utils.write_to_csv(data,'scholars_df_random_collab_distance.csv')


    def iterate_peers_for_scholar(self, row):
        name = row[1]['scholar_name']
        peers_set = set()
        collab_dist_list=list()
        for i in range(1, 11):
            peer_name= row[1]['peer' + str(i)]
            peer_name = peer_name.split(';')[0]
            peers_set.add(peer_name)
        for peer in peers_set:
            if not type(peer) is str:
                continue
            print('peer {}'.format(peer))
            distance=self.get_collaboration_distance(name, peer)
            if distance:
                print(f"The collaboration distance between {name} and {peer} is: {distance}")
                collab_dist_list.append(distance)
            else:
                print(f"No collaboration distance between {name} and {peer} is found")
        if len(collab_dist_list)>0:
            minimum = min(collab_dist_list)
            maximum = max(collab_dist_list)
            average = sum(collab_dist_list) / len(collab_dist_list)
            print(f"The count, min, mx, avg collaboration distance for {name} is: {len(collab_dist_list)}, {minimum}, {maximum}, {average}")
            return name, len(collab_dist_list), minimum, maximum, average
        else:
            return name, 0, 0, 0, 0

if __name__ == '__main__':
    utils = Utils()
    collab_dist=CollabDistance()
    collab_dist.claude_iterate_peers()
    # collab_dist.model_iterate_peers()
    # collab_dist.random_iterate_peers()


