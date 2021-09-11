# Get local gravity

## Get the local lattitude, longitude, and height
Right click on the [Google map](https://www.google.com/maps/@30.5270658,114.360334,20z) to find lattitude and longitude.
For instance, LIESMARS 325 Wuhan University is at 30.527194644960165, 114.36038022476181 in WGS84.
You may also use [baidu coordinate picker坐标拾取器](https://api.map.baidu.com/lbsapi/getpoint/index.html)
But it gives lattitudes and longitudes in a baidu coordinate system.

Find the Ellipsoidal height from GPS by use the GetSensorData app on an Android phone.

The Ellipsoidal height at LIESMARS lab 325 is about 40 m.
The Geoid height at Wuhan University is about -10 m as can be checked from 
[the geoid height calculator](https://www.unavco.org/software/geodetic-utilities/geoid-height-calculator/geoid-height-calculator.html) 
which also gives the ortho height, 50 m.

## Compute the local gravity

### Method 1
Use the simple [local gravity calculator](https://www.sensorsone.com/local-gravity-calculator/).
For the above example, 
Input latitude 30.527194644960165, height 50 meters, leading to local gravity 9.79351 m/s^2. 

## Method 2
Calculate local gravity with EGM2008 by using [the gravity tool in geographiclib](https://geographiclib.sourceforge.io/html/Gravity.1.html).
For the above example, we first install the EGM2008 model following [instructions here](https://geographiclib.sourceforge.io/html/gravity.html).
Then we invoke the Gravity program as below.
```
./Gravity -n egm2008 -d /geographiclib-code/gravity --input-string "30.527194644960165 114.36038022476181 40"
```
which gives
```
0.00036 -0.00005 -9.79341
```
