import urllib.request as urlreq
from bs4 import BeautifulSoup
import pandas as pd
from utils import Utils





class BIU_CS_scholars:

    def get_scholars(self, df):
        user_agent = 'Mozilla/5.0 (Windows; U; Windows NT 5.1; en-US; rv:1.9.0.7) Gecko/2009021910 Firefox/3.0.7'
        headers = {'User-Agent': user_agent, }
        url = "https://cs.biu.ac.il/faculty"

        request = urlreq.Request(url, None, headers)  # The assembled requestprint(html.read())
        response = urlreq.urlopen(request)
        data = response.read()  # The data u need
        # print(data)
        bsObj = BeautifulSoup(data, "html.parser")
        list1 = bsObj.findAll('a', {"class": "card__heading-link"})
        for scholar_data in list1:
            scholar=scholar_data.text
            scholar=scholar.strip().replace('Prof. ','').replace('Dr. ','').replace('Emeritus ','')
            print(scholar)
            df.loc[len(df)] = [scholar]


if __name__ == '__main__':
    utils=Utils()
    scholars = BIU_CS_scholars()
    df = pd.DataFrame(columns=['scholar name'])
    scholars.get_scholars(df)
    utils.write_to_csv(df,r'scholars_list.csv')

