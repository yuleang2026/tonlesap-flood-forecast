/**
 * Google Earth Engine Export Script:
 * Spatio-Temporal Flood Extent Forecasting (Tonle Sap Lake & Lower Mekong Basin)
 *
 * Exports aligned 12-day monsoon composites (May-Nov, 2018-2025) containing:
 *   - VV, VH (Sentinel-1 IW GRD, speckle-filtered dB)
 *   - rain_sum (CHIRPS 12-day accumulated precipitation in mm)
 * Plus static terrain & permanent water reference GeoTIFF:
 *   - elevation (SRTM 30m), slope (degrees), perm_water (JRC occurrence >= 80%)
 *
 * Usage:
 *   1. Open https://code.earthengine.google.com/
 *   2. Paste this script and click "Run".
 *   3. Start export tasks in the "Tasks" tab -> downloads to Google Drive folder.
 *   4. Place exported GeoTIFFs into data/raw/ locally.
 */

// -----------------------------------------------------------------------------
// 1. Configuration
// -----------------------------------------------------------------------------
var ROI = ee.Geometry.Rectangle([103.5, 11.3, 105.7, 13.6]); // Tonle Sap + Lower Mekong
var START_YEAR = 2018;
var END_YEAR = 2025;
var MONSOON_START_MONTH = 5;   // May
var MONSOON_END_MONTH = 11;    // November
var CYCLE_DAYS = 12;           // Matches Sentinel-1 revisit cycle
var ORBIT_PASS = 'DESCENDING'; // Keep orbit geometry consistent across cycles
var EXPORT_CRS = 'EPSG:32648'; // WGS 84 / UTM zone 48N (Cambodia)
var EXPORT_SCALE = 30;         // 30m matches SRTM DEM & JRC native resolution (fits 400GB Drive)
var DRIVE_FOLDER = 'tonlesap_flood_raw';

Map.centerObject(ROI, 8);
Map.addLayer(ROI, {color: '00FFFF'}, 'Study ROI', false);

// -----------------------------------------------------------------------------
// 2. Static Layers (DEM, Slope, JRC Permanent Water)
// -----------------------------------------------------------------------------
var srtm = ee.Image('USGS/SRTMGL1_003').clip(ROI);
var elevation = srtm.select('elevation').toFloat();
var slope = ee.Terrain.slope(elevation).rename('slope').toFloat();

var jrc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').clip(ROI);
var permWater = jrc.select('occurrence').gte(80).rename('perm_water').toFloat();

var staticStack = elevation.addBands([slope, permWater]);

Export.image.toDrive({
  image: staticStack,
  description: 'tonlesap_static_dem_jrc',
  folder: DRIVE_FOLDER,
  fileNamePrefix: 'static_dem_jrc',
  region: ROI,
  scale: EXPORT_SCALE,
  crs: EXPORT_CRS,
  maxPixels: 1e10
});

// -----------------------------------------------------------------------------
// 3. Dynamic 12-Day Composites (Sentinel-1 SAR + CHIRPS Rainfall)
// -----------------------------------------------------------------------------
var s1Collection = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(ROI)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
  .filter(ee.Filter.eq('orbitProperties_pass', ORBIT_PASS))
  .select(['VV', 'VH']);

var chirpsCollection = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
  .filterBounds(ROI)
  .select('precipitation');

// Build a 12-day composite for a given start date
function buildCycleComposite(startDate) {
  var start = ee.Date(startDate);
  var end = start.advance(CYCLE_DAYS, 'day');

  var s1Window = s1Collection.filterDate(start, end);
  var s1Count = s1Window.size();

  // Median mosaic reduces edge artifacts; focal_median suppresses radar speckle
  var s1Comp = ee.Image(ee.Algorithms.If(
    s1Count.gt(0),
    s1Window.median().focal_median(1.5, 'circle', 'pixels'),
    ee.Image.constant([-9999, -9999]).rename(['VV', 'VH']).toFloat()
  )).clip(ROI);

  var rainComp = chirpsCollection
    .filterDate(start, end)
    .sum()
    .rename('rain_sum')
    .unmask(0)
    .toFloat()
    .clip(ROI);

  return s1Comp.addBands(rainComp)
    .set('system:time_start', start.millis())
    .set('s1_count', s1Count)
    .set('date_str', start.format('YYYY-MM-dd'));
}

// Generate cycle start dates for each monsoon season (May 1 - Nov 30)
for (var year = START_YEAR; year <= END_YEAR; year++) {
  var seasonStart = ee.Date.fromYMD(year, MONSOON_START_MONTH, 1);
  var seasonEnd = ee.Date.fromYMD(year, MONSOON_END_MONTH, 30);
  var totalDays = seasonEnd.difference(seasonStart, 'day');
  var nCycles = totalDays.divide(CYCLE_DAYS).floor();

  var offsets = ee.List.sequence(0, nCycles.subtract(1)).map(function(i) {
    return seasonStart.advance(ee.Number(i).multiply(CYCLE_DAYS), 'day');
  });

  var yearComposites = ee.ImageCollection.fromImages(offsets.map(buildCycleComposite))
    .filter(ee.Filter.gt('s1_count', 0));

  // Export one multi-band GeoTIFF per year (or export per cycle if ROI scale is 10m-30m)
  var cycleList = yearComposites.toList(30);
  var listSize = cycleList.size().getInfo();

  for (var c = 0; c < listSize; c++) {
    var img = ee.Image(cycleList.get(c));
    var dateStr = img.get('date_str').getInfo();

    Export.image.toDrive({
      image: img.select(['VV', 'VH', 'rain_sum']).toFloat(),
      description: 'tonlesap_cycle_' + dateStr,
      folder: DRIVE_FOLDER,
      fileNamePrefix: 'cycle_' + dateStr,
      region: ROI,
      scale: EXPORT_SCALE,
      crs: EXPORT_CRS,
      maxPixels: 1e10
    });
  }
}
