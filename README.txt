Weather Fields, Exposure Maps, and Climate Damages
Replication files

Public repository: https://github.com/kutlulev/WFEMCD

Python 3.11 is recommended. From this folder, run:

python -m pip install -r Code/requirements.txt
python Code/main_estimate.py

Code/main_estimate.py is the single entry point. It reads the included files in Cleaned_Data, runs the estimates and simulations, and creates all reported tables and figures in Output.

Data sources

USDA NASS Quick Stats: https://quickstats.nass.usda.gov/
PRISM Climate Group: https://prism.oregonstate.edu/
U.S. Census Bureau TIGER/Line county files: https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html
USDA NRCS Soil Data Access: https://sdmdataaccess.sc.egov.usda.gov/
