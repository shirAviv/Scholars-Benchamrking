from utils import Utils

class Academic_age:
    def __init__(self):
        self.peers_df=utils.load_csv_data_to_df('BIU_scholars_peers_data.csv')
        self.peers_df.drop_duplicates(subset=['id'], inplace=True)
        # utils.write_to_csv(self.peers_df,"BIU_scholars_peers_data.csv")

    def get_age(self, counts):
        last=counts.split(';')[0].strip()
        first=counts.split(';')[-2].strip()
        if first==last:
            return 1
        first=first.split(':')[0].strip()
        last=last.split(':')[0].strip()
        return (int(last)-int(first))

    def get_academic_age_distance(self, scholar_age, peer):
        peer_data=self.peers_df.loc[self.peers_df['name']==peer,'counts_by_year']
        if len(peer_data)==0:
            return -1
        peer_data=peer_data.values[0]
        if len(peer_data) == 0:
            return -1
        peer_age=self.get_age(peer_data)
        if peer_age>0:
            return (abs(scholar_age-peer_age))
        else:
            return -1

    def iterate_peers(self):
        claude_data = utils.load_csv_data_to_df('scholars_df_with_claude.csv')

        for row in claude_data.iterrows():
            name, count, minimum, maximum, average = self.iterate_peers_for_scholar(row)
            if name is None:
                continue
            row_index = claude_data.index[claude_data['scholar name'] == name].tolist()
            if not row_index:
                print(f"Error: No row found where {'scholar name'} equals {name}.")
                continue

            row_index = row_index[0]  # Assume only one match
            updates = [('count', count), ('minimum', minimum), ('maximum', maximum), ('average', average)]
            for column, value in updates:
                if column not in claude_data.columns:
                    claude_data[column] = None  # Add the new column with default None values
                claude_data.at[row_index, column] = value
            utils.write_to_csv(claude_data, 'scholars_df_calude_age_distance.csv')

    def iterate_peers_for_scholar(self, row):
        orig_name = row[1]['scholar name']
        name_parts=orig_name.split(' ')
        name=name_parts[-1]+' '+name_parts[0]
        name_data=self.peers_df.loc[self.peers_df['name']==name,'counts_by_year']
        if len(name_data)==0:
            print(f"Error: No data found where {'scholar name'} equals {name}.")
            return None, -1, -1, -1, -1
        name_data=name_data.values[0]
        if len(name_data) == 0:
            return None, -1, -1, -1, -1
        age = self.get_age(name_data)
        if age<=0:
            print(f"Error: No age found where {'scholar name'} equals {orig_name}.")
            return None, -1, -1, -1, -1
        peers_set = set()
        academic_age_dist_list=list()
        for i in range(1, 11):
            peer = row[1]['peer' + str(i)]
            peer_details = peer.split(';')
            if len(peer_details) != 2:
                continue
            peer_name = peer_details[0].strip()
            peers_set.add(peer_name)
        for peer in peers_set:
            age_diff=self.get_academic_age_distance(age, peer)
            if age_diff>-1:
                # print(f"The academic age distance between {name} and {peer} is: {age_diff}")
                academic_age_dist_list.append(age_diff)
            else:
                print(f"No academic age distance between {name} and {peer} is found")
        if len(academic_age_dist_list) > 0:
            minimum = min(academic_age_dist_list)
            maximum = max(academic_age_dist_list)
            average = sum(academic_age_dist_list) / len(academic_age_dist_list)
            print(
                f"The count, min, mx, avg collaboration distance for {orig_name} is: {len(academic_age_dist_list)}, {minimum}, {maximum}, {average}")
            return orig_name, len(academic_age_dist_list), minimum, maximum, average
        else:
            return orig_name, 0, 0, 0, 0


if __name__ == '__main__':
    utils = Utils()
    academic_age=Academic_age()
    academic_age.iterate_peers()