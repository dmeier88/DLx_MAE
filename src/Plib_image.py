#! /usr/bin/env python
"""
    provides common functions of standard image processing for direct use by MPL modules. Functions are callable directly with image data as numpy or NIFTI object and return processed results in specific spported data formats (numpy, nibabel, itk, csv).

"""
import Plib_log
import Plib_fileIO
import Plib_filters

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
import copy


def logMsg(aLogger, aText, aStatus):
    if aLogger: aLogger.logMsg(aText, aStatus)

def CopyImageOrient(fImgName,fRefName,fResultName,fFlipAxes):
    """DEPRECATED: copy orientation header info from Nibabel object fRefName into fImgName. write new Nifti image as fResultName. Note: copies only qform parameters, NOT sform
        
        """
    import numpy
    import Plib_fileIO
 
    if fFlipAxes: fFlipAxes=[float(xx) for xx in fFlipAxes.split(',')]
    img = Plib_fileIO.readNifti(fImgName)
    refimg = Plib_fileIO.readNifti(fRefName)
    hdr = img.header
    refhdr = refimg.header
    aBuf=refhdr.get_qform()
    if fFlipAxes:
        bb=numpy.identity(4)
        numpy.fill_diagonal(bb,fFlipAxes)
        aBuf=numpy.dot(aBuf,bb)
    hdr.set_qform(aBuf)

    # write image using the Nifti class method:
    Plib_fileIO.writeNifti(img, fResultName )

# =============================================================
# =============================================================
def GetImageDataType(fNiftiImg,**keywords):
    """returns datatype of NIFTI object. If fNiftiImg is string, reads the associated file.
    DEPRECATED: use Plib_nifti_GetNiftiDataType() instead (same syntax)"""

    import Plib_nifti
    print ("WARNING: Plib_Image.GetImageDataType() is deprecated, use Plib_nifti.GetNiftiDataType()")
    return Plib_nifti.GetNiftiDataType(fNiftiImg,**keywords)
 
# ================================================================
# ================================================================
def GetVolCenter(fImgData, **keywords):
    """return representation of image center, based on geometry or image content
    fImageData: 3D numpy array
    keywords:
        ijk=[20,30,40] : determine center from/as absolute coordinates  
        ijk=[0.4,0.5,0.5] : determine center from coordinates relative to image size
        method='object' : find object center: threshold at mean intensity and use centroid
        method='intensity': find center as max. image intensity/energy, i.e projection of summed intensties
        if no valid method is provided, the geometric volume center is returned by default
        offset= [0.1, -0.1, 0] : additional offset to image center in absolute or relative coords
    """
    import numpy as np
    import Plib_log

    aKPar={'log': None,  # logger object
               'ijk': [] ,#  coordinates absolute or relative to image size
               'method': '', # object: object centroid, geometry: image center , intensity: place of max.image "content",
              'offset': np.zeros((3,)) # additional offset to add to determined center (also as relative or absolute coords)
                }

    if keywords:
       for xx in keywords: aKPar[xx]=keywords[xx]

    aImgCenter=[]
    aImgSize=np.append(np.asarray(fImgData.shape),1)

    if 'intensity' in aKPar['method'].lower(): # peak intensity
            aProj=[(1,1),(2,0),(0,0)] # projection dimensions
            aSEnergy=[ np.sum(np.sum(fImgData,xx[0]),xx[1]) for xx in aProj]
            aImgCenter=[np.argmax(xx) for xx in aSEnergy]
            Plib_log.logMsg(aKPar['log'],"Slice location as max. of image intensity: %s" %(str(aImgCenter)),'info')

    if 'obj' in aKPar['method'].lower(): # center of object
            aBGThresh=np.mean(fImgData) # separate object from background
            aImgCenter=np.median(np.argwhere(fImgData>aBGThresh),0)
            Plib_log.logMsg(aKPar['log'],"Slice location as object centroid: %s" %(str(aImgCenter)),'info')

    # if aImgCenter is not yet defined at this point, we expect to have ijk as either reative or absolute coord:
    if not np.any(aImgCenter):
        if aKPar['ijk']:
            if len(aKPar['ijk']) != 3 :
                Plib_log.logMsg(aKPar['log'],"invalid ijk parameter, expected 3 absolute or rel. coords  but got %i" %(len(aKPar['ijk'])),'warning')
            else:
                if max(aKPar['ijk'])<1: # relative coordinates
                    aImgCenter=np.round(aKPar['ijk']*aImgSize[:3])
                    Plib_log.logMsg(aKPar['log'],"Slice location as relaive coordinates: %s -> %s" %(str(aKPar['ijk']), str(aImgCenter)),'info')
                else:
                    aImgCenter=aKPar['ijk'] # absolute coordinates
                    Plib_log.logMsg(aKPar['log'],"Slice location as absolute coordinates:  %s" %(str(aImgCenter)),'info')

    if not np.any(aImgCenter): # geometry center as default
        aImgCenter=np.round([.5,.5,.5]*aImgSize[:3])
        Plib_log.logMsg(aKPar['log'],"no valid option found. Choosing geometric image center:  %s" %(str(aImgCenter)),'warning')

    if np.any(aKPar['offset']):
        aCenterOffset = np.asarray(aKPar['offset'])
        if all(np.abs(aCenterOffset)<1): aCenterOffset=np.round(aCenterOffset*aImgSize[:3]) # values <1 are interpreted as fractions of image size
        aImgCenter+=aCenterOffset
        Plib_log.logMsg(aKPar['log'], "additional offset to:  %s" % (str(aImgCenter)), 'info')

    return aImgCenter



# =============================================================
# =============================================================
def Otsu(fImgData,**keywords):
    """Otsu's method for automated thresholding. Based on scikit-image package
    https://github.com/scikit-image/scikit-image/blob/master/skimage/filters/thresholding.py#L230
    """
    import numpy as np

    aKPar={ 'log': None,  # logger object
            'bins': 64 ,#  number of bins to compute histogram
              }

    if keywords:
       for xx in keywords: aKPar[xx]=keywords[xx]


    hist, bin_centers = np.histogram(fImgData, bins=aKPar['bins'], density=False)
    hist = hist.astype(float)
    bin_centers=bin_centers[1:]
    # class probabilities for all possible thresholds
    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]

    # class means for all possible thresholds
    mean1 = np.cumsum(hist * bin_centers) / weight1
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / weight2[::-1])[::-1]

    # Clip ends to align class 1 and class 2 variables:
    # The last value of `weight1`/`mean1` should pair with zero values in
    # `weight2`/`mean2`, which do not exist.
    variance12 = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = np.argmax(variance12)
    threshold = bin_centers[:-1][idx]

    return threshold


# =============================================================
# =============================================================
def GetVolWinLev(fImgData,  fPercentile, **keywords):
    """return window&level  based on percentile range
    fImgData: image array
    fPercentile: percentile range , note that percentiles are given in %, NOT fractions, e.g. [5,95]
    keywords:
    otsu=False: if true use Otsu's method to determine bg threshold, default = mean intensity
    threshscale=1.0 : scale bg threshold by this factor, set to 0 to use entire image w/o bg thresholding
    lowdirect=True:  set to exclude bg thresholding when calculating lower percentile
    mask: provide arbitrary mask image to use instead of bg thresholding
    bins=64 : bins to use for histogram (used only for Otsus)
    asMinMax= True: return range as min,max. otherwise as window&level (max-min, (max+min)/2)
    log: logger object

    """

    import numpy as np
    import Plib_log

    aKPar={ 'log': None,  # logger object
            'bins': 64 ,#  number of bins to compute histogram (for Otsus only)
            'mask': None, # image mask
            'threshscale': 1.0 ,# fraction of bg threshold to use for background separation, set to zero to use entire image
            'otsu' : False ,# use Otsu's method to determine background threshold (default = mean intensity)
            'lowdirect': True , # determine lower percentile w/o bg thresholding

            'asMinMax': True # return range as min max, otherwise W&L
            }

    if keywords:
       for xx in keywords: aKPar[xx]=keywords[xx]


    if np.any(aKPar['mask']):
        aVoxCount=np.count_nonzero(aKPar['mask'])
        Plib_log.logMsg(aKPar['log'], "using custom mask (%i voxels considered , %.f%%" % (aVoxCount, 100. * aVoxCount / np.prod(fImgData.shape)), 'info')

        aCLim=np.percentile(fImgData[aKPar['mask']], fPercentile)
    else:
        if aKPar['otsu']: aBGThresh=float(Otsu(fImgData,bins=aKPar['bins']))
        else: aBGThresh=float(np.mean(fImgData) ) # estimate mean of entire image as BG threshold
        aBGThresh*=aKPar['threshscale']
        aVoxCount=np.count_nonzero(fImgData>aBGThresh)
        Plib_log.logMsg(aKPar['log'],"scaled bg threshold = %.2f (%i voxels considered , %.f%%" %(aBGThresh,aVoxCount,100.*aVoxCount/np.prod(fImgData.shape)),'info')

        aCLim=np.percentile(fImgData[fImgData>aBGThresh], fPercentile)

    if aKPar['lowdirect']: aCLim[0] = np.percentile(fImgData, fPercentile[0])

    aLogStr = "Auto W&L with percentile range %s: "%(str(fPercentile))
    if aKPar['asMinMax']:
        aRes= aCLim
        aLogStr += "min,max=%s" % (str(aRes))

    else: # interpret aParamSet['WL'] directly as [min,max]
        aRes=[np.diff(aCLim)[0],np.sum(aCLim)/2]
        aLogStr += "W&L=%s" % (str(aRes))

    Plib_log.logMsg(aKPar['log'],aLogStr,'info')
    return aRes

# =============================================================
# =============================================================
def isRangeVector(fValue):
    """checks if fValue contains a value pair to define a range vector.
    """
    if not fValue: return False
    try: aLen = len(fValue)
    except: return False
    try: aVal = [float(xx) for xx in fValue]
    except: return False
    return aLen == 2 and aVal[0] != aVal[1]

# =============================================================
# =============================================================
def Histogram(fImageData, **keywords):
    """build histogram for fImageData (numpy array). keywords:
    'bins': 'fd',  # number of histogram bins, edge vector or method string (see numpy.histogram for details:
            https://numpy.org/doc/stable/reference/generated/numpy.histogram_bin_edges.html#numpy.histogram_bin_edges
    'percentile': [0,100],  # percentile for range to include, values outside of range are ignored
    'mass': False,  # return probability mass function, i.e sum(Hist)=1
    'pad': False,  # pad histogram & bin vector with zeros at either end (e.g. for fill plot to return to baseline)
    'padoffset': 0.00001,  # offset of padded bin edge
    'density': False,  # return a probability density function, i.e. sum (aHist*aBinWidth) = 1

    returns dict with:
        'histogram' : histogram values/counts
        'binedges' : vector with bin edges (len(histogram) + 1)
        'bincenter' : vector with bin center (same length as 'histogram')
        'binwidth' : vector with bin widths (may not be equal based on method)

        'mass': as provided,  # true if histogram is returned as probability mass function
        'density': as provided,  # true if histogram is returned as probability density function
        'pad': as provided,  #  true if histogram is padded with zeros at either end (e.g. for fill plot to return to baseline)

    """
    import numpy as np

    # ---------- defaults & keys
    aKPar = {'bins': 'fd',  # number of histogram bins, edge vector or method string
             'percentile': [],  # percentile for range to include
             'range': [],  # absolute range of data values to include (overrides percentile)
             'mass': False,  # return probability mass function, i.e sum(Hist)=1
             'pad': False,  # pad histogram & bin vector with zeros at either end (e.g. for fill plot to return to baseline)
             'padoffset': 0.00001,  # offset of padded bin edge
             'density': False,  # return a probability density function, i.e. sum (aHist*aBinWidth) = 1
             }

    if keywords:
        for xx in keywords: aKPar[xx] = keywords[xx]

    # --- create result dict, add bin edges
    aBinPar={'bins': aKPar['bins']}
    # 'percentile' and 'range' we define as being not set unless it contains 2 distinct numeric values:
    # note that range is ignored by np.histogram if bin edges are also given, i.e. range should be used
    # by np.histogram_bin_edges:
    if isRangeVector( aKPar['percentile'] ) : aBinPar['range']=np.percentile(fImageData,aKPar['percentile'])
    if isRangeVector( aKPar['range'] ) : aBinPar['range'] = aKPar['range']
    aRes={'binedges': np.histogram_bin_edges(fImageData, **aBinPar),
          'mass':aKPar['mass'] , 'pad' :  aKPar['pad'], 'density': aKPar['density'] }

    # --- histogram
    aHist =np.histogram(fImageData,bins=aRes['binedges'], density=aKPar['density'] )
    aRes['histogram']=aHist[0]

    # --- pad with zeros at beginning and end
    # e.g. for fill-plots to ensure the fill returns to the x-axis
    if aKPar['pad']:
        aRes['binedges']= np.insert(aRes['binedges'],[0,len(aRes['binedges'])] ,
                         [aRes['binedges'][0]-aKPar['padoffset'],aRes['binedges'][-1]+aKPar['padoffset']])
        aRes['histogram']= np.insert(aRes['histogram'][0],[0,len(aRes['histogram'])], [0,0] )

    # --- variations
    aRes['binwidth'] = np.diff(aRes['binedges'])
    aRes['bincenter']=0.5 * (aRes['binedges'] + np.append(aRes['binedges'][1:], 0))[:-1]

    # -- normalize to a prob.mass function (such that sum(hist) = 1)
    # note this is different from the prob.density function, which has sum(Hist*binwidth)=1
    if aKPar['mass']:
        aRes['histogram']=aRes['histogram'].astype(np.float32)/np.sum(aRes['histogram']).astype(np.float32)

    return aRes

def buildROI(fImgData,fLabelStr,filter=None):
    if not fLabelStr: return None
    if isinstance(fLabelStr,str): aLabels = fLabelStr.split(',')
    elif isinstance(fLabelStr,int): aLabels = [fLabelStr]
    else: aLabels = fLabelStr
    aRes = np.zeros(fImgData.shape)
    for xx in aLabels:
        if isinstance(xx,str) and '-' in xx:
            aRange = [int(yy) for yy in xx.split('-')]
            aRes += np.logical_and(fImgData >= aRange[0], fImgData <= aRange[1])
        else:
            aRes += fImgData == int(xx)
    if filter:
        pass
        # ToDo: filter series
    return aRes

# =============================================================
# =============================================================
def ApplyFilterSeries(fImgData, fFilterList,**keywords):
    """executes a generic image filtering sequence, consisting of steps as
    defined in fFilterList.
     fImgData:  numpy array with image data only. header is optional and passed separately as header= keyword. loading from NIFTI file is optional via inFile= keyword, in which case fImgData is ignored.
     fFilterList: list of strings with filter names and parameters, e.g. ['erode,kernel=3', 'thresh,min=0', ...]

     Filter steps starting with # are ignored/skipped
     returns (filteredImage, header)
     keywords:
      log=None : logger object
      inFile='': read input data from NIFTI file (ignore fImgData)
      resetslope=False: reset NIFTI header slope/offset to 1/0
      savestep='': filename root for saving a NIFTI result for each filter step (debugging).Note that saving steps with a numpy input (i.e. w/o header) will result in images w/o orientation info
      stepsuffix='' : suffix to append to filename when savestep is set
      header: NIFTI header struct (as provided in nibabel.header) used for certain filter steps and for saving intermediate results
      onFailure: behavior if a single step fails. string for logger level. default='warning'
      returnNifti: default returns a tuple with (data, header). returnNifti=True, a new (nibabel) nifti object is created and returned instead.
      outFile: save result to file

      FilterSeries Variables:

      All MPff_ functions defined in MPlib_Filters are available to the MPlib_Image.ApplyFilterSeries function, which executes a series of filter functions in memory without generating intermediate files. The basic mechanism is that the result of step N-1 is passed to step N. To permit more complex filter pipelines with multiple inputs, the filter series supports user-defined variables, which are managed via special functions:
              MPff_vardef: store current data1 image in user-defined variable
              MPff_varload: recall user defined variable into current data1
              MPff_varclear: clear a user-defined variable
              MPff_vareval: evaluate an expression composed of user-defined variables, e.g. '(X+Y)*Z'
        This requires passing a dictionary containing all the user variables as 'var' keyword to the filter functions above. See MPlib_Image.ApplyFilterSeries and MPff_vardef etc. for more details.


    """


    import numpy as np

    fLogger=None
    fSaveStepOutName='' # filename (path & root) for saving indiv. step results
    fSaveStepSuffix='_step%02d_%s' # pattern to generate step result output name
    fHeader=None
    fInFile=''
    fOutFile=''
    fOnFailure='warning'
    fReturnNifti=False

    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'inFile' in keywords: fInFile=keywords['inFile']
        if 'outFile' in keywords: fOutFile=keywords['outFile']
        if 'header' in keywords: fHeader=keywords['header']
        if 'savestep' in keywords: fSaveStepOutName=keywords['savestep']
        if 'stepsuffix' in keywords: fSaveStepSuffix=keywords['stepsuffix']
        if 'onFailure' in keywords: fOnFailure=keywords['onFailure']
        if 'returnNifti' in keywords: fReturnNifti=keywords['returnNifti']


    if not fFilterList: return fImgData

    # -----  catch call with empty list
    aValidSteps=sum([len(xx)>1 and not xx.startswith('#') for xx in fFilterList])
    if aValidSteps<1:
        if fLogger: fLogger.logMsg("no valid filter steps. returning original image." ,'info')
        return fImgData

    # -----  pre-parse filter steps
    # get a count of actual active filter steps, if zero we can bail:
    # we do this after the load, because the call may be with a filename.
    aDisabledFilterStepCount = [xx.startswith('#') for xx in fFilterList]
    if not aDisabledFilterStepCount or all(aDisabledFilterStepCount):
        if fLogger: fLogger.logMsg( 'no active filter steps. returning.', 'info')
        return fImgData
    else:
        if fLogger: fLogger.logMsg( '%i active filter steps:' %(len(fFilterList)-sum(aDisabledFilterStepCount) ), 'info')

    # -- make working copy. This array (data1) is altered in the series:
    data1=np.copy(fImgData)

    # --- initial nonzero voxel count
    # the count of voxels!=0 is used as a simple metric to judge filter effects in the log, i.e. if the count does not change, the filter step likely had no effect. Each filter step function (MPff_...) does provide this count upon exit
    if fLogger: fLogger.logMsg("Initial nonzero voxel count (NZC): %i" %( np.count_nonzero(data1)),'info')

    # ----- go through filter Series:
    aCC=0
    for ii,xx in enumerate(fFilterList):
        # ------ '#' is used to comment out a step
        if not xx or xx.startswith('#'): continue
        aCC+=1
        if fLogger: fLogger.logMsg("filter step %02d.%s. current range =%.2f - %.2f. " %(ii,xx,float(np.min(data1)),float(np.max(data1))),'info')
        data1=FilterCall(xx,data1 ,log=fLogger)

    return data1


# =============================================================
# =============================================================
def FilterCall(fFilterArgString, fImgData, **keywords):
    """generic wrapper to call MPff_ filter function, with the function name as the first part of fFilterArgString.
        fFilterArgString: filter name + args as string, e.g. 'erode, kernel=3, reps=2'
        fImgData : numpy array with image data.
        returns: filtered image data. Note what is returned is NOT the same numpy object
        Note that **keywords are passed directly to the filter function,e.g. image header and log
        for details see MPlib_Filters and also MPlib_Image.ApplyFilterSeries

        keywords:
            log: logger object
            onFailure: exception handling, string for LogMsg: 'info','warning','error'. E.g.setting onFailure='error' will throw an exception when a filter function encounters an error, whereas 'warning' and 'info' (under default logger behavior) will log the event but otherwise continue.
    """

    fLogger = None
    fOnFailure = 'warning'

    if keywords:
        if 'log' in keywords: fLogger = keywords['log']
        if 'onFailure' in keywords: fOnFailure = keywords['onFailure']

    # ------ parse key value string:
    # expected format: ' FunctionName, arg1=val1, arg2=val2 ...'
    # we do not at this point parse anything other than the FunctionName, because we're still agnostic re. the actual function.
    # Since the format of the parameters is defined by the function, we're better off calling the full parsing once we know what parameters to expect. An example is MPff_vareval, which has an expression string that may contain brackets, but brackets by the parser are interpreted as a list indicator.
    # note all function names are defined lowercase
    aFnName = fFilterArgString.split(',')[0].strip().lower()
    if not aFnName.startswith('MPff_'):
        aFnName = 'MPff_' + str(aFnName)
    else:
        aFnName = str(aFnName)

    if not hasattr(Plib_filters, aFnName):
        if fLogger: fLogger.logMsg( "filter function not found: %s. ignored." %aFnName, 'warning')
        return fImgData

    # ------ get function object from string:
    aMyFunctionObject = getattr(Plib_filters, aFnName)

    # regarding performance and data buffer: All MPff_ functions should be self-sufficient and always return a pointer to the result array, which may or may not be the original data1 that was passed. Because in many cases copies and typecasting are necessary, using the same pair of arrays throughout a filter series cannot be guaranteed.

    # call Filter:
    # in case of failure we only issue a warning and return the unfiltered array. This is because failures can occur based on user parameters, and we do not want an entire filter series to crash because of one step. This behavior can be changed via the "OnFailure" keyword, i.e set onFailure='error'

    data2 = aMyFunctionObject(fImgData, fFilterArgString, **keywords)
    try:
        pass
        # data2=aMyFunctionObject(fImgData,fFilterArgString,**keywords)
    except Exception as aErr:
        if fLogger: fLogger.logMsg( "filter function call failed (%s)" % (str(aErr)), fOnFailure)
        return fImgData

    return data2


# =============================================================
# =============================================================
def ShiftNegativeVal( fImgData, clip=False, shift=True,min=0,log=None,removeNan=True):
    """shift or clip negative values in fImgData (e.g. to prevent aliasing when casting to uint
    fImgData: numpy array or itk image with image data
    clip: if True, values <minVal will be set to minval
    shift: if True, the entire image intensity is offset -=minval"""
    import numpy as np
    import SimpleITK as sitk
    import Plib_log

    # ---- itk support:

    try:  aIsITK = isinstance(fImgData, sitk.SimpleITK.Image)
    except: aIsITK=False
    if aIsITK:
        aMinMaxFilter = sitk.MinimumMaximumImageFilter()
        aMinMaxFilter.Execute(fImgData)
        #aMax = aMinMaxFilter.GetMaximum()
        aMinVal = aMinMaxFilter.GetMinimum()
        # filter.Dispose()
        if aMinVal>=min: return fImgData
        if clip:
            aa = sitk.ClampImageFilter()
            aa.SetLowerBound(min)
            Plib_log.logMsg(log, "clipping itk image at min of %.1f" % (min), 'info')

            aRes = aa.execute(fImgData)
            return aRes
        if shift:
            Plib_log.logMsg(log, "shifting itk image from min of %.1f to %.1f" % (aMinVal,min), 'info')
            fImgData -= (aMinVal + min)
            return fImgData

    # non-itk, we assume numpy
    aMinVal=fImgData.min()
    if aMinVal>=min: return

    # ---------- clip negative values
    if clip :
        aClipCount=np.sum(fImgData<min)
        if aClipCount>0:
            Plib_log.logMsg(log,"clipping %i voxels with values<%.1f" %(aClipCount,aMinVal) ,'info')
            fImgData[fImgData<min]=min
    if shift:
        Plib_log.logMsg(log,"shifting intensity range to bring %.1f to %.1f." %(aMinVal,min) ,'info')
        fImgData -= (aMinVal + min)

    return fImgData

# =============================================================
# =============================================================
def ITK_HistogramMatching( fImg, fRefImg,**keywords):
    """applies ITK's histogram matching filter
        
    fImg:  filename or ITK image object of image to adjust
    fRefImg:  filename or ITK image object of reference image
    keywords:
        log: logger object
        thresholdAtMean=True: use threshold at mean intensity to obtain object ROI (background removal)
        histbin=100 : number of histogram bins to use when matching
        matchpoints=3 :number of points used to match the histograms, ~ equivalent to order
        outName='outname.nii.gz' : name of result output image (optional, default ='', in which case the rseult object is returned to caller but no output is written to file.
    """
    
    import SimpleITK as sitk
    import Plib_log

    # itk function syntax:
    # HistogramMatchingImageFilter self, Image image1, Image image2, uint32_t numberOfHistogramLevels, uint32_t numberOfMatchPoints, bool thresholdAtMeanIntensity)
    # itk::simple::HistogramMatching (const Image &image1, const Image &image2, uint32_t numberOfHistogramLevels=256u, uint32_t numberOfMatchPoints=1u, bool thresholdAtMeanIntensity=true)


    # ---------- defaults & keys
    aKPar = {'log': None,  # logger object
             'thresholdAtMean': True,  # separate object from background
             'histbin': 100,  # number of histogram bins
             'matchpoints': 3,  # number of matchpoints
             'outHistPlot': '' , # save histogram PNG
             'oAdjCurvePlot': '' , # save histogram PNG
             'outName': ''  # save result to file
    }

    if keywords:
        for xx in keywords: aKPar[xx] = keywords[xx]

    # ---------- read input image
    if isinstance(fImg, str):
        Plib_log.logMsg(aKPar['log'], "reading input %s." % (fImg), 'info')
        aInputImg = sitk.Cast(sitk.ReadImage(str(fImg)), sitk.sitkFloat32)
    else:
        aInputImg = fImg
  # ---------- read reference image
    if isinstance(fRefImg, str):
        Plib_log.logMsg(aKPar['log'], "reading reference %s." % (fRefImg), 'info')
        aRefImg = sitk.Cast(sitk.ReadImage(str(fRefImg)), sitk.sitkFloat32)
    else:
        aRefImg = fRefImg

    # ----------- set parameters
    Plib_log.logMsg(aKPar['log'], "histbin=%i, matchpts=%i, meanThresh=%s."
                     % (aKPar['histbin'],aKPar['matchpoints'],str(aKPar['thresholdAtMean'])), 'info')

    corrector = sitk.HistogramMatchingImageFilter()
    #corrector.SetInput(aInputImg)
    #corrector.SetReferenceImage(aRefImg)
    corrector.SetNumberOfHistogramLevels(aKPar['histbin'])
    corrector.SetNumberOfMatchPoints(aKPar['matchpoints'])
    if aKPar['thresholdAtMean']: corrector.ThresholdAtMeanIntensityOn()

    # match datatype
    if aInputImg.GetPixelIDValue() != aRefImg.GetPixelIDValue():
        Plib_log.logMsg(aKPar['log'], "images must have same datatype. Casting input from %s to ref. type %s"
                         % (aInputImg.GetPixelIDTypeAsString(), aRefImg.GetPixelIDTypeAsString()), 'info')

        aInputImg=sitk.Cast(aInputImg,aRefImg.GetPixelIDValue())
        #castor = sitk.CastImageFilter()
        #castor.SetOutputPixelType(sitk.sitkUInt16)
        #a2=castor.Execute(aInputImg)


    # -----------run
    output = corrector.Execute(aInputImg,aRefImg)

    # ----------- optional save to file (type from filename)
    if aKPar['outName']:
        # even though pixelID is reported as float, the save does save as UINT16 ?
        # http://simpleitk.org/SimpleITK-Notebooks/01_Image_Basics.html
        Plib_log.logMsg(aKPar['log'], "saving adjusted image as %s." % (aKPar['outName']), 'info')
        sitk.WriteImage(output, aKPar['outName'])

    # ----------- optional histogram plot showing the correction
    if aKPar['outHistPlot']:
        import Plib_Plot
        import numpy as np
        # fRefData is optional (e.g. for direct matching to absolute intensities):
        aPlotOptions={'colors' : ['k','g','r'], 'bins':90, 'alpha':0.1, 'smooth':15,
                      'style': 'fill','out': aKPar['outHistPlot'], 'legend':['orig','ref','adjusted'],
                      'log' : aKPar['log']
                      }
        aData_orig = sitk.GetArrayFromImage(aInputImg)
        aData_ref = sitk.GetArrayFromImage(aRefImg)
        aData_corrected = sitk.GetArrayFromImage(output)
        Plib_log.logMsg(aKPar['log'], "saving QC histogram plot as %s." % (aKPar['outHistPlot']), 'info')

        if aKPar['thresholdAtMean']:
            aThresholds=[np.mean(aData_orig),np.mean(aData_ref),np.mean(aData_corrected)]
            Plib_log.logMsg(aKPar['log'], "mean thresholds applied: orig=%.1f, ref=%.1f, corr=%.1f"
                             % (aThresholds[0],aThresholds[1],aThresholds[2]), 'info')

            Plib_Plot.HistPlot(None,[aData_orig[aData_orig>aThresholds[0]],
                                      aData_ref[aData_ref>aThresholds[1]],
                                      aData_corrected[aData_corrected>aThresholds[2]] ],**aPlotOptions)
        else:
            Plib_Plot.HistPlot(None,[aData_orig,aData_ref,aData_corrected ],**aPlotOptions)

    if aKPar['oAdjCurvePlot']:
        # this will build a 2D plot with the adjustment curve, reconstructed
        import Plib_Plot
        import numpy as np
        Plib_log.logMsg(aKPar['log'], "reconstructing mapping...." , 'info')

        # reconstruct the correction curve:
        aData_orig = sitk.GetArrayFromImage(aInputImg)
        aData_corrected = sitk.GetArrayFromImage(output)
        xx1,ai=np.unique(np.round(aData_orig),return_index=True)
        yy1=aData_corrected.flatten()[ai]
        aP0=[np.min(aData_orig), np.max(aData_orig)]
        Plib_Plot.Plot2d(None, [  (aP0, aP0, 'g--'), (xx1, yy1, 'r-') ] ,outPNG=aKPar['oAdjCurvePlot'],legend=['unity','mapping'],log=aKPar['log'])

    return output


# =============================================================
# =============================================================
def isUnsigned(fType, itk=False):
    """returns true if fType is an unsigned datatype"""
    if itk:
        aUnsignedLUT = [sitk.sitkUInt8,sitk.sitkUInt16,sitk.sitkUInt32, sitk.sitkUInt64 ]
        return  fType in aUnsignedLUT
    else:
        aUnsignedLUT = [ 'uint','uchar','ushort','unsigned']
        return any( [xx in fType for xx in aUnsignedLUT] )

# =============================================================
# =============================================================
def ITK_GetMetaDataAsDict(fITKImage, **keywords):
    """returns dictionary with meta/header info of itk image
    """

    aRes = {}
    for xx in fITKImage.GetMetaDataKeys():
        try: aRes[xx]=fITKImage.GetMetaData(xx)
        except: pass

    return aRes

# =============================================================
# =============================================================
def ITK_DataType(fNewTypeString, **keywords):
    """returns simple itk enum equivalent for datatype described by fNewTypeString
        #  ITK datatypes:
        # http://simpleitk.github.io/SimpleITK-Notebooks/01_Image_Basics.html
        # ITK data types: sitkUInt8,sitkInt8,sitkUInt16,sitkInt16,sitkUInt32,
        #                 sitkInt32,sitkUInt64,sitkInt64,sitkFloat32,sitkFloat64,
        #                 sitkComplexFloat32,sitkComplexFloat64,sitkVectorUInt8,
        #                 sitkVectorInt8,sitkVectorUInt16,sitkVectorInt16,sitkVectorUInt32,
        #                 sitkVectorInt32,sitkVectorUInt64,sitkVectorInt64,sitkVectorFloat32,
        #                 sitkVectorFloat64,sitkLabelUInt8,sitkLabelUInt16,sitkLabelUInt32,
        #                 sitkLabelUInt64

        # NOT (yet) supported: sitkComplexFloat32,,sitkVectorUInt8,sitkVectorInt8,sitkVectorUInt16,
        #       sitkVectorInt16,sitkVectorUInt32,sitkVectorInt32,sitkVectorUInt64,
        #       sitkVectorInt64,sitkVectorFloat32,sitkVectorFloat64,sitkLabelUInt8,
        #       sitkLabelUInt16,sitkLabelUInt32,sitkLabelUInt64
        
        keyword:
            matchtype: 'match' or 'contain'. Type of matching string to LUT
        
     """
    
    import SimpleITK as sitk

    fMatchType = 'match'  # for matching typestring, vs. 'contain'
    fLogger = None

    if 'matchtype' in keywords: fMatchType = keywords['matchtype']
    if 'log' in keywords: fLogger = keywords['log']

    aTypeLUT = [('uint8,uchar,DT_UINT8,NIFTI_TYPE_UINT8',sitk.sitkUInt8),  # /! unsigned char. / val=1
            ('int8, char,DT_INT8,NIFTI_TYPE_INT8', sitk.sitkInt8),  # /! signed char. / val=0
            ('int16,short,DT_INT16,NIFTI_TYPE_INT16',sitk.sitkInt16),  # /! signed short. / val=2
            ('int32,DT_INT32,NIFTI_TYPE_INT32',sitk.sitkInt32),  # /! signed int. / val=4
            ('float,float32,DT_FLOAT32,NIFTI_TYPE_FLOAT32', sitk.sitkFloat32),  # /! 32 bit float. / val=8
            ('complex64,DT_COMPLEX64,NIFTI_TYPE_COMPLEX64', sitk.sitkComplexFloat64),  # /! 64 bit complex = 2 32 bit floats. / val = 11
            ('float64,double,DT_FLOAT64,NIFTI_TYPE_FLOAT64',sitk.sitkFloat64),  # /! 64 bit float = double. / val=9
            ('ushort,uint16,DT_UINT16,NIFTI_TYPE_UINT16',sitk.sitkUInt16),  # / unsigned short (16 bits)     / val =3
            ('uint32,DT_UINT32,NIFTI_TYPE_UINT32',sitk.sitkUInt32),  # / unsigned int (32 bits)   / val=5
            ('int64,DT_INT64,NIFTI_TYPE_INT64', sitk.sitkInt64),  # / long long (64 bits)      / val=6
            ('uint64,DT_UINT64,NIFTI_TYPE_UINT64', sitk.sitkUInt64),  # / unsigned long long (64 bits) / val=7
            ]

    if 'contain' in fMatchType:
        aMatch = [ii for ii, xx in enumerate(aTypeLUT) if fNewTypeString in xx[0]]
    else:
        aMatch = [ii for ii, xx in enumerate(aTypeLUT) if fNewTypeString in xx[0].split(',')]


    if len(aMatch) < 1:
        import Plib_log

        aMsg = "No match found for type string %s." % (fNewTypeString)
        Plib_log.logMsg(fLogger, aMsg, 'error')
        raise Exception(aMsg)
    if len(aMatch) > 1:
        import Plib_log
        Plib_log.logMsg(fLogger, "multiple (%i) matches found for type string %s. Choosing first: %s" % ( len(aMatch), fNewTypeString, aTypeLUT[aMatch[0]]), 'warning')

    aNewType = aTypeLUT[aMatch[0]][1]

    return (aNewType)

# =============================================================
# =============================================================
def ITK_TypeCast(fImg, fNewType, **keywords):
    """type casting itk image object"""
    # ---------- defaults & keys
    import SimpleITK as sitk
    import Plib_log

    aKPar = {'log': None,
             'clip': False ,
             'shift': True,
             'min': 0 ,
            }

    if keywords:
        for xx in keywords: aKPar[xx] = keywords[xx]

    aImg2=ShiftNegativeVal( fImg,  clip=aKPar['clip'],  shift=aKPar['shift'],min=aKPar['min'],log=aKPar['log'])

    aITKtype=ITK_DataType(fNewType,**aKPar)
    Plib_log.logMsg(aKPar['log'], "casting itk image to type %s -> %s" %(fNewType,str(aITKtype)), 'info')
    return sitk.Cast(aImg2, aITKtype)

# =============================================================
# =============================================================
def NII2ITK( fNiftiImg,log=None):
    """build new itk image from nifti (nibabel) struct"""
    import Plib_nifti

    data = Plib_nifti.GetNiftiDataAsNumpy(fNiftiImg)
    origin = [float(fNiftiImg.header['qoffset_x']),  float(fNiftiImg.header['qoffset_y']),  float(fNiftiImg.header['qoffset_z'])]
    orientation =  Plib_nifti.NiftiQuat2Mat(fNiftiImg.header)  # Plib_nifti.NIFTIGetOrientationMatrix(a.header)
    voxel = fNiftiImg.header['pixdim'][1:4]
    aRes =  ITK_makeImage( data=data, orientation=orientation, origin=origin, voxel=voxel,log=log)
    return aRes

# =============================================================
# =============================================================
def ITK_makeImage( data=None, size=None, orientation=None, origin=None, voxel=None,ref=None,log=None,lps=False,flipData=True):
    """build a new ITK image from reference (ref), numpy data array (data), dimensions (size)
    returns simpleITK image object
    orientation: give as vox2ras (4x4) or 3x3
    """
    import SimpleITK as sitk
    import numpy as np
    if ref is not None:
        # --- clone from existing ITK image sitk.GetArrayFromImage(data)
        pass
    elif data is None:
        if size is None:
            Plib_log.logMsg(log, "cannot create itk image: need size,data array or ITK reference image", 'warning')
            return None
        data = np.zeros(size)

    # NIFTI reference:
    # data = Plib_nifti.GetNiftiDataAsNumpy(img)
    # origin = [float(a.header['qoffset_x']),  float(a.header['qoffset_y']),  float(a.header['qoffset_z'])]
    # orientation =  Plib_nifti.NiftiQuat2Mat(a.header) Plib_nifti.NIFTIGetOrientationMatrix(a.header)
    # voxel = a.header['pixdim'][1:4]
    aLPS = np.array( [[-1,0,0],[0,-1,0],[0,0,1]]).astype(np.double)

    if flipData: aData = np.moveaxis(data, [0, 1, 2], [2, 1, 0])
    else: aData = data
    image_out = sitk.GetImageFromArray(aData)
    if origin is not None:
        if lps: aOrigin = np.array([-1,-1,1]) * origin
        else: aOrigin = origin
        image_out.SetOrigin(aOrigin)
    if voxel is not None: image_out.SetSpacing(np.array(voxel).astype(np.float64))
    if orientation is not None:
        if lps:  aOrientation = np.matmul(aLPS,orientation[:3,:3])
        else: aOrientation = orientation[:3, :3]
        image_out.SetDirection(aOrientation.astype(np.double).reshape(9))
    return image_out

# =============================================================
# =============================================================
def ITK_vox2ras( fImg,ignoreOrigin=False, ignoreVoxel=False,lps=False) :
    """get ijk2ras matrix from itk image"""
    aOrientation = np.array(fImg.GetDirection()).reshape(3, 3)

    if ignoreOrigin: aOrigin = np.zeros(3)
    else: aOrigin = fImg.GetOrigin()

    if ignoreVoxel: aVoxel = np.ones(3)
    else: aVoxel = fImg.GetSpacing()

    if lps: aLPS = np.array([[-1, 0, 0,0], [0, -1, 0,0], [0, 0, 1,0],[0,0,0,1]]).astype(np.double)
    else: aLPS = np.identity(4)

    aVox2RAS = np.pad(aOrientation, [(0, 1), (0, 1)],constant_values=0)
    aVox2RAS[:3,3] = aOrigin
    aVox2RAS[3, :] = [0,0,0,1]
    aScale = np.pad(aVoxel,(0,1),constant_values=1)*np.identity(4)
    aRes = np.matmul(aLPS, np.matmul(aVox2RAS,aScale))
    return aRes

# =============================================================
# =============================================================
def ITK_N4BiasFieldCorrection( fImg, **keywords):
    """apply ITK's N4 Bias correction
        
        fImg:  filename or ITK image object
        keywords:
            log:            logger object (None)
            mask:           optional mask image (None)
            histBin:        number of histogram bins (200)
            keepLevel:      maintain histogram level (True)
            returnBField:   returns/writes biasfield v
            shrink:         shrink factor (3)
            convergence:    convergence threshold criterion (0.001)
            fwhm:           biasfield full-width half max (0.15)
            maxIterations:  max. number of iterations at each level ( (1, 1, 2) )
            controlPoints:  size of BSpline mesh = controlPoints-3) (4)
            outType:        type conversion ('native')
            outName:        save result to file ('')
            outFieldName:   save result biasfield to file ('')

     """
 
    import SimpleITK as sitk
    import scipy.ndimage
    import Plib_log
    import numpy as np

    # ---------- defaults & keys
    aKPar={'log': None,  # logger object
               'mask': None, # optional mask image
               'histBin': 200, # number of histogram bins
               'keepLevel': True, # maintain histogram level
               'returnBField': True, # returns/writes biasfield
               'shrink':3 ,  # shrink factor
               'convergence': 0.001, #  convergence threshold criterion
               'fwhm': 0.15, # biasfield full-width half max
               'maxIterations':  (1, 1, 2), # max. number of iterations at each level
               'controlPoints':  4, #  (size of BSpline mesh = controlPoints-3)
               'outType': 'native',
               'filter_pre': [],  # filter series to apply before bias corr
               'filter_post': [],  # filter series to apply after bias corr
               'outName': '' , # save result to file
               'outFieldName': ''  # save result biasfield to file

    }

    if keywords:
       for xx in keywords: aKPar[xx]=keywords[xx]

    # ---------- read input image
    if isinstance(fImg,str):
        aInputImg0 = sitk.ReadImage(str(fImg))
    else: aInputImg0=fImg

    # ---------- apply (optional input filter)
    if aKPar['filter_pre']:
        aInputImg, _ = ApplyFilterSeries(aInputImg0, aKPar['filter_pre'], log=aKPar['log'])
    else: aInputImg=aInputImg0

    # ---------- read optional mask image
    # if not a str we assume we have an ITK object already !!
    if aKPar['mask']:
        if isinstance(aKPar['mask'],str):
            if aKPar['log']: aKPar['log'].logMsg('loading mask image: %s' %aKPar['mask'], 'info')
            maskImage = sitk.ReadImage( aKPar['mask'] )
        else:  maskImage = aKPar['mask']
        #ITK_TypeCast(fImg, fNewType, **keywords)
        maskImage = sitk.Cast(maskImage, sitk.sitkUInt8)

    # ---------- otherwise generate mask image
    else:
        if aKPar['log']: aKPar['log'].logMsg('generating mask via Otsu', 'info')
        maskImage = sitk.OtsuThreshold(aInputImg, 0, 1, 200 )

    # ----------- cast to float
    aInputDataType=aInputImg.GetPixelID() # remember input datatype for re-casting later
    aInputImgBuf = sitk.Cast(aInputImg, sitk.sitkFloat32)

    # ----------- create filter object
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    # ----------- set algorithm parameters
    corrector.SetMaximumNumberOfIterations(aKPar['maxIterations'])
    corrector.SetBiasFieldFullWidthAtHalfMaximum(aKPar['fwhm'])
    corrector.SetNumberOfHistogramBins(aKPar['histBin'])
    corrector.SetConvergenceThreshold(aKPar['convergence'])


    #statisticsFilter = sitk.StatisticsImageFilter()
    corrector.SetGlobalDefaultCoordinateTolerance(1.0e-4)
    corrector.SetGlobalDefaultDirectionTolerance(1.0e-4)

    # ----------- optional downsample
    # note the N4BiasFieldCorrectionImageFilter does not return the biasfield and only
    # the subsampled image, so subsampling triggers the following actions: 1) compute
    # biasfield of subsampled image, 2) filter biasfield, 3) upsample biasfield,
    #  4) apply biasfield to orriginal image

    if aKPar['shrink']!=1:
        aResampleDim=[aKPar['shrink']] * aInputImg.GetDimension()
        aOrigSize = np.asarray(aInputImg.GetSize())
        if aKPar['log']: aKPar['log'].logMsg('downsampling image by factor %i'%aKPar['shrink'], 'info')
        aInputImgBuf = sitk.Shrink(aInputImgBuf,aResampleDim )
        maskImage = sitk.Shrink(maskImage, aResampleDim)


    # ----------- run
    output = corrector.Execute(aInputImgBuf, maskImage)

    # ----------- calculate biasfield
    if aKPar['returnBField'] or aKPar['outFieldName'] or  aKPar['shrink']!=1:
        #  sitk.N4BiasFieldCorrectionImageFilter does not return the bias field directly, so we have to recalculate. If we have applied the filter to a subsampled image, then we need the biasfield to apply it to the fullsize input.
        #  sitk.DivideImageFilter() is not practical, because it sets div0 to a max. value instead or inf or nan. The value is datatype dependent and difficult to get rid of, so we opt for doing the division in numpy directly.

        aInBuf = sitk.GetArrayFromImage(aInputImgBuf)
        aOutBuf = sitk.GetArrayFromImage(output)

        np.seterr(divide='ignore',invalid='ignore')  # avoid div. by zero warning
        aBB=np.divide(aOutBuf,aInBuf)
        aBB[np.isnan(aBB)]=0
        aBB[np.isinf(aBB)]=0
        # reduce noise & outliers:
        aBB2=scipy.ndimage.filters.median_filter(aBB, size=3)
        # replace only holes:
        aBB[aBB==0]=aBB2[aBB==0]
        aBB[aBB == 0] = 1 # by default leave outside unchanged

        # FIX: need to define IRK image aBField from aBB, i.e. get aBB back into ITK format
        aBField=sitk.GetImageFromArray(aBB)
        #aInputImg.CopyInformation(aBField)
        
        # --- upsample
        if aKPar['shrink'] != 1:
            aBField = sitk.Expand(aBField,aResampleDim)
            aPrePadSize= np.asarray(aBField.GetSize())
            aPadFilter=sitk.ConstantPadImageFilter()
            # sitk update to 1.2 led to an error (on linux, not macOS) when passing a numpy array instead of a standard python int
            # as workaround we explicitly cast to int:
            aUpper=[int(xx) for xx in aOrigSize- aPrePadSize]
            aPadFilter.SetPadLowerBound([0,0,0])
            #aPadFilter.SetPadUpperBound(list(aOrigSize- aPrePadSize))
            aPadFilter.SetPadUpperBound(aUpper)
            aFF=aPadFilter.GetPadUpperBound()
            
            aBField=aPadFilter.Execute(aBField)
            #aBField=aPadFilter.Execute(aBField,[0,0,0],aOrigSize- aPrePadSize, 0)
            # multiply filter insists on identical orientation to input:
            aBField.CopyInformation(aInputImg)

            output=sitk.GetImageFromArray(np.multiply(sitk.GetArrayFromImage(aInputImg),sitk.GetArrayFromImage(aBField)))
            output.CopyInformation(aInputImg)
    
            # ----------- keep histogram level
    if aKPar['keepLevel']:
        aInBuf = sitk.GetArrayFromImage(output)
        aOldMean= np.mean(aInBuf[aInBuf>np.mean(aInBuf)])

        output = ITK_HistogramMatching( output, sitk.Cast(aInputImg, sitk.sitkFloat32))
        aOutBuf = sitk.GetArrayFromImage(output)
        aNewMean = np.mean(aOutBuf[aOutBuf > np.mean(aOutBuf)])
        if aKPar['log']: aKPar['log'].logMsg('adjusted histogram mean from %.1f to %.1f' %(aOldMean, aNewMean), 'info')
    # ---------- apply (optional post filter)
    if aKPar['filter_post']:
        output, _ = ApplyFilterSeries(output, aKPar['filter_post'], log=aKPar['log'])

    # ----------- optional type casting
    if aKPar['outType']:
        if aKPar['log']: aKPar['log'].logMsg('casting result image to %s' %str(aKPar['outType']), 'info')
        if 'native' in aKPar['outType']: aCastType=aInputDataType
        else : aCastType=aKPar['outType']
        if isUnsigned(aCastType): aShift=True
        else:  aShift=False
        output=ITK_TypeCast(output, aCastType,log=aKPar['log'],shift=aShift)

    # ----------- optional save to file (type from filename)
    if aKPar['outName']:
        if aKPar['log']: aKPar['log'].logMsg('saving bias-corrected image as %s' %str(aKPar['outName']), 'info')
        sitk.WriteImage(output, str(aKPar['outName']))
    if aKPar['outFieldName']:
        if aKPar['log']: aKPar['log'].logMsg('saving bias field image as %s' %str(aKPar['outFieldName']), 'info')
        sitk.WriteImage(aBField, str(aKPar['outFieldName']))


    if aKPar['returnBField']: return (output,aBField)
    else: return output


def ITKreg_Resize(fImage, **keywords):
    """resample image to new size (& optionally orientation). Intended to change voxel dimensions without changing the
    orientation
    fImage : filename or itk object of image to resize
    keywords:
        ref             : filename or itk object of reference image
        voxdim          : list or numpy array with explicit new voxel dimensions
        type            : explicit type casting to new datatype.  See ITK_ParseDataType for supported strings
        interpolator    : string with interpolation method. See ITK_ParseInterpolator for supported strings
        applyOrientation: Flag to apply orientation info from ref image (if False only voxel dimensions are used)
        log             : logger object
        outname         : string with output filename to save resampled image
        clip            : range [min,max] of intensity values to clip
        reportclipped   : flag to report the amount of clipped data to log
    returns ITK object of new image
    """

    import numpy as np
    import SimpleITK as sitk

    fInterp=sitk.sitkLinear

    # ---------- defaults & keys
    aKPar = {'log': None,  # logger object
                 'ref': None,  # reference image to take size info from
                 'voxdim': None,  # provide voxel dimension explicitly (ignore ref)
                 'size': None,  # provide image dimensions explicitly, ignore voxdim and ref
                 'matchRefSize': True,  # if ref is provided, enure final dimensions match
                 'type': None,  # explicit type casting to new datatype
                 'applyOrientation': False,  # applies orientation info/matrix from ref.
                 'reportClipped': True,  # typecast for output image (native = use original image datatype)
                 'clip': None,  # intensity range
                 'interpolator': 'linear',
                 'outname': ''
                 }

    if keywords:
        for xx in keywords: aKPar[xx] = keywords[xx]

    # ToDo: generic function to do optional read if provided a string
    if isinstance(fImage,str):
        aImg = sitk.ReadImage(str(fImage))
    else: aImg=fImage

    if aKPar['ref']:
        if isinstance(aKPar['ref'],str):
            aRefImg = sitk.ReadImage(str(aKPar['ref']))
        else: aRefImg=aKPar['ref']

    else:
        if not aKPar['voxdim'] :
            aKPar['log'].logMsg( "missing parameter: need either reference image or explicit voxel size." , 'error')
            return None

    if aKPar['interpolator']: fInterp=ITK_ParseInterpolator(aKPar['interpolator'])

    resample = sitk.ResampleImageFilter()
    resample.SetInterpolator(fInterp)

    if aKPar['ref']:
        resample.SetReferenceImage(aRefImg)
        aRefSpacing=np.array(aRefImg.GetSpacing())
        aKPar['log'].logMsg( "resampling to reference image with spacing %s" % str(aRefSpacing), 'info')
    else:
        aRefSpacing=np.array(aKPar['voxdim'])
        resample.SetOutputSpacing(aRefSpacing)
        aKPar['log'].logMsg( "resampling to spacing %s" % str(aKPar['voxdim']), 'info')

    if aKPar['ref'] and aKPar['applyOrientation'] :
        aKPar['log'].logMsg( "applying orientation info from reference image" , 'info')
        resample.SetOutputDirection(aRefImg.GetDirection())
        resample.SetOutputOrigin(aRefImg.GetOrigin())
    else:
        resample.SetOutputDirection(aImg.GetDirection())
        resample.SetOutputOrigin(aImg.GetOrigin())

    if aKPar['type']:
        try: resample.SetOutputPixelType( ITK_ParseDataType(aKPar['type']) )
        except Exception as aErr:
            aKPar['log'].logMsg( "could not set output datatype to %s (%s). Will use input type." % (aKPar['type'],str(aErr)), 'warning')
        else:
            aKPar['log'].logMsg( "casting output datatype to %s. " % str(aKPar['type']), 'info')


    orig_size = np.array(aImg.GetSize(), dtype=np.int16)
    orig_spacing = np.array(aImg.GetSpacing())
    new_size = orig_size*(orig_spacing/aRefSpacing)
    new_size = np.ceil(new_size).astype(np.int16) #  Image dimensions are in integers
    if aKPar['ref'] and any(new_size!=aRefImg.GetSize()) and aKPar['matchRefSize'] :
        aKPar['log'].logMsg( "projected new size (%s) does not match reference size (%s). Fixing. " % ( str(new_size),str(aRefImg.GetSize())), 'warning')
        new_size=aRefImg.GetSize()
    if aKPar['size']:
        new_size=aKPar['size']
        aKPar['log'].logMsg( "override with explicit dimensions: %s. " % str(aKPar['size']), 'info')

    new_size = [int(s) for s in new_size]
    resample.SetSize(new_size)
    aKPar['log'].logMsg( "changing size from %s to %s (interpolator=%s)" % (str(orig_size),str(new_size),str(aKPar['interpolator'])), 'info')

    newimage = resample.Execute(aImg)
    # clip values outside a given range:
    # e.g. nonlinear interpolators can cause overshoots and create negative values near edges etc.
    if aKPar['clip']:
        aKPar['log'].logMsg( "clipping to range %s" % (str(aKPar['clip'])), 'info')
        aData = sitk.GetArrayFromImage(newimage)

        if aKPar['reportClipped'] :
            aBuf1=aData < aKPar['clip'][0]
            aData[aBuf1] = aKPar['clip'][0]
            aCount1=np.count_nonzero(aBuf1)
            aBuf1 = aData > aKPar['clip'][1]
            aCount2 = np.count_nonzero(aBuf1)
            aData[aBuf1] = aKPar['clip'][1]
            aKPar['log'].logMsg( "clipped %i voxels < %.2f and %i voxels > %.2f" % (aCount1,aKPar['clip'][0],aCount2,aKPar['clip'][1]), 'info')

        else:
            aData[ aData < aKPar['clip'][0] ] = aKPar['clip'][0]
            aData[ aData > aKPar['clip'][1] ] = aKPar['clip'][1]

        #  build new ITK image object: (aData is a copy)
        updatedITKimage = sitk.GetImageFromArray(aData)
        updatedITKimage.CopyInformation(newimage)
        newimage=updatedITKimage


    if aKPar['outname'] :
        aKPar['log'].logMsg( "saving resampled image as %s" % (str(aKPar['outname'])), 'info')
        sitk.WriteImage(newimage, str(aKPar['outname']))


    return newimage


def ITK_ParseInterpolator(fInterpolatorString, **keywords):
    """parse interpolator type from string or itk enum.
        supported strings fInterpolatorString: 'nearest','lin',bspline','gauss','sinc'
        suported integers:  sitk.sitkNearestNeighbor,sitk.sitkLinear,sitk.sitkBSpline,sitk.sitkGaussian,sitk.sitkHammingWindowedSinc
        returns interpoator type (itk enum)
     """
    # makes CONTAIN string match with strings in LUT
    import SimpleITK as sitk

    # ---------- defaults & keys
    aParamSet = {'log': None,  # logger object
                 }
    if keywords:
        for xx in keywords: aParamSet[xx] = keywords[xx]

    # ---------- LUT
    aInterpolatorLUT = (('nearest', sitk.sitkNearestNeighbor), ('lin', sitk.sitkLinear), ('bspline', sitk.sitkBSpline),
                        ('gauss', sitk.sitkGaussian), ('sinc', sitk.sitkHammingWindowedSinc))
    # sitkCosineWindowedSinc, sitkWelchWindowedSinc, sitkLanczosWindowedSinc, sitkBlackmanWindowedSinc)
    #   we also support passing an integer (sitk enum) directly:
    aValidInterpolatorList = (sitk.sitkNearestNeighbor, sitk.sitkLinear, sitk.sitkBSpline, sitk.sitkGaussian,
                              sitk.sitkHammingWindowedSinc)
    if isinstance(fInterpolatorString, int):
        if fInterpolatorString in aValidInterpolatorList:
            aInterpolator = [fInterpolatorString]
        else:
            aInterpolator = []
    else:
        aInterpolator = [xx[1] for xx in aInterpolatorLUT if xx[0] in fInterpolatorString.lower()]
    if len(aInterpolator) > 1:
        MPlib_Log.LogMsg(aParamSet['log'],
                         "multiple matches found for interpolator %s. Using first." % (fInterpolatorString), 'warning')
    if len(aInterpolator) < 1:
        MPlib_Log.LogMsg(aParamSet['log'], "NO matches found for interpolator %s. exit" % (fInterpolatorString),
                         'error')

    return aInterpolator[0]


# =============================================================
# =============================================================
def iScaleImage(fImgName,fShiftMinFlag,fScaleMaxFlag, fScale, fResultName):
    """shifts image intensities:
        fShiftMinFlag=True: shifts min to zero
        fScaleMaxFlag=True: scales max to 1
        both: normalizes to [0,1]
        fScale : multiplier
        writes scaled/normalized nifti to fResultName
     """

    import Plib_fileIO
    import Plib_nifti

    img = Plib_fileIO.readNifti(fImgName)
    # pointer to data array:
    data = img.get_data()
    if fShiftMinFlag==True: data-=data.min()
    if fScaleMaxFlag==True:
            fScale=float(fScale)/float(data.max())
    if fScale!=1:
        # this forces a copy so we need a new image:
        data=data.astype('float')*fScale
        hdr = img.header
        res = Plib_nifti.makeNifti (data,header=hdr)
        Plib_fileIO.writeNifti(res, fResultName)
    else: Plib_fileIO.writeNifti(img , fResultName)

# =============================================================
# =============================================================
def VerifyMatchingImageSpecs(aRefHdr, aOpHdr,**keywords):
    """verify that images match in dimensions, pixelsize, orientation etc.
    each value test is specified by a tuple with a tolerance and a response string,
    e.g. 'origin': (0.01 , 'warning')  means that a warning is issued if the sum of
    origin differences is > 0.01. The tuples can be passed as individual keywords or
    as a dict with strings given csv pairs, e.g. { 'voxelsize': '0.01,warning' , ...}
    aRefHdr, aOpHdr:  nibabel nifti header object or dict

    returns: dict with match results and action string:
        { 'dimension': (True, 'ignore'),'voxelsize':(False,'warning'), ... }

    keywords:
    log=None : logger object. Note that without logger object, warnings or exceptions will not execute
    report=True : report differences to log (regardless of action)
    dimension=(1e-3,'error'),  # behavior for image dimension mismatch
    voxelsize=(1e-2,'warning'),  # behavior for voxelsize dimension mismatch
    orientation=(1e-5,'warning'),  # behavior for image orientation mismatch
    origin=1e-3,'warning'),  # behavior for image origin mismatch
    datatype=(True,'ignore'),  # behavior for datatype mismatch
    diffDict': {} # dictionary with above par as csv pairs
    """

    import Plib_log
    import numpy as np

    # ---------- defaults & keys
    aKPar = {'log': None,  # logger object
             'report': True,  # log all tests
             'dimension': (1e-3,'error'),  # behavior for image dimension mismatch
             'voxelsize': (1e-2,'warning'),  # behavior for voxelsize dimension mismatch
             'orientation': (1e-5,'warning'),  # behavior for image orientation mismatch
             'origin': (1e-3,'warning'),  # behavior for image origin mismatch
             'datatype': (True,'ignore'),  # behavior for datatype mismatch
             'diffDict': {} # dictionary with above par as csv pairs
             }

    if keywords:
        for xx in keywords: aKPar[xx] = keywords[xx]


    # ---- parse diffDict
    for xx in aKPar['diffDict']:
        if not isinstance(aKPar['diffDict'][xx],str): continue
        aBuf=aKPar['diffDict'][xx].split(',')
        try:
            aKPar[xx]=(float(aBuf[0]),aBuf[1].strip())
        except:
            Plib_log.logMsg(aKPar['log'], 'could not parse diffDict field (%s=%s)'%(xx, aKPar['diffDict'][xx]), 'warning')

    aOrientationFields = ['quatern_b', 'quatern_c', 'quatern_d']
    aOriginFields = ['qoffset_x', 'qoffset_y', 'qoffset_z']

    # --- measure actual differences:
    aDiffActual={
        'voxelsize' : np.sum(np.abs(aRefHdr['pixdim'][1:4] - aOpHdr['pixdim'][1:4])),
        'orientation' : np.sum([abs(aRefHdr[xx] - aOpHdr[xx]) for xx in aOrientationFields]),
        'origin' : np.sum([abs(aRefHdr[xx] - aOpHdr[xx]) for xx in aOriginFields]),
        'dimension' : np.sum(np.abs(aRefHdr['dim']-aOpHdr['dim'])),
        'datatype': aRefHdr['datatype'] == aOpHdr['datatype']
        }

    # ---compare against tolerances:
    aMatch={}
    aExceptionSet = False # if set we throw an exception
    for xx in aDiffActual:
        # -- compare
        if isinstance(aKPar[xx][0],bool): aMatch[xx]=(aDiffActual[xx],aKPar[xx][1])
        else: aMatch[xx]=(aDiffActual[xx]<aKPar[xx][0],aKPar[xx][1])
        # -- build report string
        aDiffStr="  %s = %.5f (>%f: %s)" % (xx, aDiffActual[xx], aKPar[xx][0],aMatch[xx])
        if aKPar['report']: Plib_log.logMsg(aKPar['log'], aDiffStr, 'info')
        # -- issue warning
        if not aKPar[xx][1]=='ignore' and not aMatch[xx]:
            Plib_log.logMsg(aKPar['log'], '  %s mismatch: %s' %(xx,aDiffStr), 'warning')
            if 'error' in aKPar[xx][1]: aExceptionSet=True

    # ---- throw exception if requested:
    if aExceptionSet:
        Plib_log.logMsg(aKPar['log'], 'image mismatches detected.' , 'error')

    # --- return match results dict, each value is tuple (True/False, action)
    return aMatch


def list2Range(fList, **keywords):
    """compress list to consecutive ranges, e.g. [1,2,3,4,7,8,9,13] -> [1-4,7-9,13]
    """
    from itertools import groupby
    from operator import itemgetter

    aKPar = {'log': None,  # logger object
             'compress': True,
             'asString': False,
             'separator': ',',
             'sort': True

             }
    if keywords:
        for xx in keywords: aKPar[xx] = keywords[xx]

    if aKPar['asString']: aKPar['compress'] = True

    # group consecutive labels together:
    if aKPar['sort']:
        aSortedList = sorted(fList)
    else:
        aSortedList = fList
    aGroups = [list(map(itemgetter(1), gg)) for kk, gg in groupby(enumerate(fList), lambda ix: ix[0] - ix[1])]

    aListBuf = set(aSortedList)

    if aKPar['compress']:
        aRes = [(min(xx), max(xx)) for xx in aGroups]
    else:
        aRes = aGroups

    if aKPar['asString']:
        aBuf = ['%i' % (xx[0]) if xx[0] == xx[1] else '%i-%i' % (xx[0], xx[1]) for xx in aRes]
        aRes = aKPar['separator'].join(aBuf)

    return aRes

def GetFromNestedList(fList,ii,kk):
    """returns list element at (ii,kk), applies padding if index exceeds size, i.e. uses last element [-1]"""
    try: aRow = fList[ii]
    except: aRow = fList[-1]
    try: aRes = aRow[kk]
    except: aRes = aRow[-1]
    return aRes

#  ============================================
def colorHex2RGB(fColorHexStr,norm=1.0):
    """convert color hex string(e.g. 'FF0044' to RGB tuple"""
    aRGB = [int(fColorHexStr.replace('#','')[ii:ii + 2], 16) for ii in (0, 2, 4)]
    if norm != 1.0:
        aRGB = [ float(xx)/norm for xx in aRGB]
    return aRGB
def autoContentHistogram(fData, fSliceNum,fSliceDim,percentile=[50,100],autoadj=True,adjfactor=[0.95,1.05]):
    """determine slices with content according to histogram count Returns fSliceNum slices sampled evenly over
    fPercentileRange of the per-slice image content histogram, i.e. the per-slice voxel count
    fData: binary labelmap 3D-array
    fSliceNum: desired number of views/slices
    fSliceDim: array slice dimensions, i.e. fData[:,:,xx] for fSliceDim=2
    """
    # find all slices with label content
    aAxes = [0,1,2]
    aAxes.remove(fSliceDim)
    aContentCount = np.count_nonzero(fData,axis=tuple(aAxes))
    ai = np.argwhere(aContentCount) # we define percentiles as applying only to content
    aSlices=[]
    if len(ai)<1: return aSlices
    adjust=True
    aPercentile = percentile[:]
    while adjust and len(aSlices)<fSliceNum:
        aRange = np.percentile(aContentCount[ai], aPercentile)
        aSlices = np.argwhere(np.logical_and(aContentCount>=aRange[0],aContentCount<=aRange[1]))
        #if len(aSlices)>0: aSlices = aSlices[0]
        adjust=autoadj
        if aPercentile[0]<0.001 and aPercentile[1]==100: break
        aPercentile[0] = max(0,aPercentile[0]*adjfactor[0])
        aPercentile[1] = min(100, aPercentile[1] * adjfactor[1])
    aSlices = Plib_fileIO.listFlatten(aSlices)
    # iteratively drop elements with smallest distance
    while len(aSlices)>fSliceNum:
        aDiff = np.diff(aSlices,axis=0)
        aSlices=np.delete(aSlices,np.argmin(aDiff))
    return aSlices

def getObjects(fData):
    """connected components of fData (np array), returns objects sorted by size"""
    aStructure = ndimage.generate_binary_structure(3, 2)
    # if output=None, returns a tuple with (labels, count)
    # note that scipy.ndimage.label seems to have a bug/feature where the background is included in count if
    # there are no other objects, i.e. the val[1]=1  is returned for both 1 object and 0 objects.
    # So we use len(set(aVal[0].flatten()))-1
    aVal0 = ndimage.label(fData, aStructure, output=None)
    # aObjCount0 = len(set(aVal0[0].flatten())) - 1
    aObjCount0 = aVal0[1]
    aP0 = ndimage.find_objects(aVal0[0])
    aObjects = sorted([(np.count_nonzero(aVal0[0][xx] == ii + 1), ii + 1, aP0[ii]) for ii, xx in enumerate(aP0)],
                      reverse=True)
    return aObjects
def autoContentObject(fData, fSliceNum,autoadj=True,orientation=None):
    """determine slices with content according to object size. Will get fSliceNum largest objects
    fData: binary labelmap array
    fSliceNum: desired number of views/slices
    orientation (0,1,2) dimension index for fData. If set only slice numbers for this dimension are returned,
                if None then the full object list is returned, each item as [size, label, (slice0,slice1,slice2)]

    """
    # --- get objects
    aObjects = getObjects(fData)
    """
    aStructure = ndimage.generate_binary_structure(3, 2)
    # if output=None, returns a tuple with (labels, count)
    # note that scipy.ndimage.label seems to have a bug/feature where the background is included in count if
    # there are no other objects, i.e. the val[1]=1  is returned for both 1 object and 0 objects.
    # So we use len(set(aVal[0].flatten()))-1
    aVal0 = ndimage.label(fData, aStructure, output=None)
    #aObjCount0 = len(set(aVal0[0].flatten())) - 1
    aObjCount0 = aVal0[1]
    aP0 = ndimage.find_objects(aVal0[0])
    # if we have too few objects, try eroding and see if number increases (to break large confluent objects)
    # if number does not increase we pad with adjacent slices
    # tuple with (size,label,slice)
    aObjects = sorted([(np.count_nonzero(aVal0[0][xx]==ii+1),ii+1,aP0[ii]) for ii,xx in enumerate(aP0)],reverse=True)
    """
    ii=0 # cycle through objects to split
    while len(aObjects)<fSliceNum:
        if orientation is None: ai = np.argmax(np.array([xx.stop-xx.start for xx in aObjects[ii][2]]))
        else: ai = orientation
        aP1 = list(aObjects[ii][2]) # original slicing
        aP2 = list(aObjects[ii][2])  # original slicing
        aP1[ai] = slice(aP1[ai].start,round(0.5*aP1[ai].start+0.5*aP1[ai].stop),None)
        aP2[ai] = slice(round(0.5*aP2[ai].start+0.5*aP2[ai].stop),aP2[ai].stop,None)
        aP1 = tuple(aP1)
        aP2 = tuple(aP2)
        # --- replace original object with 1st half
        aObjects[ii][0] = np.count_nonzero(aVal0[0][aP1]==aObjects[ii][1])
        aObjects[ii][2] = aP1
        # --- add new object with second half
        aObjects.append([ np.count_nonzero(aVal0[0][aP2]==aObjects[ii][1]),aObjects[ii][1],aP2])
        ii = (ii+1) % aObjCount0
        if ii == 0: aObjCount0 = len(aObjects) # update list size to avoid recycling only initial "half"
    if orientation is not None:
        # return only indices along the desired orientation
        aBuf = sorted(list(set([ round( 0.5*xx[2][orientation].start+0.5*xx[2][orientation].stop) for xx in aObjects])))
        while len(aBuf)<fSliceNum:
            ai = np.argmax(np.diff(aBuf))
            aNew = round((aBuf[ai]+aBuf[ai+1])/2)
            if aNew in aBuf: break
            else: aBuf.append(aNew)
            aBuf=sorted(list(set(aBuf)))
        return aBuf
    return aObjects
def GetSlicePlanes(fOrientation,fImgOrStr):
    """return slice dimensions for a desired fOrientation ('axi','sag','cor') given image orientation code
      fImgOrStr ('PIL','RAS',...)
      returns tuple with index of slice plane, indices of in-plane
      e.g. GetSlicePlanes('axi','PIL') returns 1,[0,2]
      """
    # get image orientation code via fImgOr = Plib_nifti.NiftiOrientationString(aLblmap)
    aORLUT = {'axi': ['AP', 'RL'], 'sag': ['AP', 'IS'], 'cor': ['RL', 'IS']}
    ai=[]
    for xx in aORLUT[fOrientation]:
        try: ai.append(fImgOrStr.index(xx[0]))
        except:
            try: ai.append(fImgOrStr.index(xx[1]))
            except: return None # invalid fImgOr
    return list(set([0,1,2]) - set(ai))[0] , ai

def GetFigureAxes(**keywords):
    """creates figure & plot axes based on either slice number, layout etc. constraints
    returns FigureObject, List of axes, axes positions
    order of precedence: 1.layout, 2.slice num, 3.figure size, i.e. if layout is given, the slice num is implied; if
    the slice num is given, the layout is determined to accommodate as many slices. If the figure size is not given
    it is the same as the layout
    keywords:
        size = [3,7] : explicit figure size (default = same as layout)
        layout = [3,7] : explicit layout of [rows,columns]
        slices = 32 : number of slices (layout determined automatically)
        topdown = True : axis order left to right, top to bottom (default). If false left to right,bottom to top
        ratio = 2.4 : figure ratio (columns/rows). used to determine layout

    aAxes=MPlib_Plot.GetFigureAxes(size=[5,3], layout=[1,1])

    """
    import numpy as np
    import matplotlib
    # -- avoid warning if backend was already set on previous import:
    import sys
    if not 'matplotlib.pyplot' in  list(sys.modules.keys()) : matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import Plib_log
    plt.ioff()

    aKPar={    'log': None,  # logger object
               'slices': 0 ,# explicit number of slices (will determine layout)
               'size': [] ,# explicit figure size (default = same as layout)
               'layout': [] ,# explicit layout of [rows,columns]
               'topdown': True, #  axis order left to right, top to bottom (default). If false left to right,bottom to top
               'asnumpy': True, #  return axes and axpos as 2D numpy array for direct indexing as [row,col]
               'ratio': 1.8 , # figure ratio (columns/rows). used to determine layout
               'facecolor': 'black', # figure background color
               'figorigin': 'lower'  # figure origin

            }

    if keywords:
       for xx in keywords: aKPar[xx]=keywords[xx]


    aRes={}

    # ----------- determine layout
    if aKPar['layout'] and np.all(aKPar['layout']):
        aRes['layout'] = aKPar['layout']
        aRes['slicenum'] = np.prod(aRes['layout'])
    else:
        # layout determined from slice Num
        try: aRes['slicenum']=aKPar['slices']
        except:
            Plib_log.logMsg(aKPar['log'], "neither layout nor slice number specified. Cannot setup figure" , 'warning')
            return None
        else:
            aC0=np.sqrt(aRes['slicenum']*aKPar['ratio']) # non-integer estimate of col. number
            aC1=np.array([np.floor(aC0),np.ceil(aC0)]) # best solution will be one of these two
            aR1=np.ceil(aRes['slicenum'] / aC1)
            aRemainder=aR1 * aC1 -aRes['slicenum']
            aOpt=np.argmin(aRemainder)
            aRes['layout'] = np.array([aC1[aOpt], aR1[aOpt]], dtype=np.uint16)

            Plib_log.logMsg(aKPar['log'], "auto layout given aspect %.1f : %i x %i " % (aKPar['ratio'],aRes['layout'][0],aRes['layout'][1]), 'info')


    if aKPar['size'] and np.all(aKPar['size']): aFigSize = aKPar['size']
    else: aFigSize = aRes['layout']

    # ----- create main figure object
    aRes['fig'] = plt.figure(figsize=aFigSize, facecolor=aKPar['facecolor']) # ,origin=aKPar['figorigin'] )

    # ----- create subplot axes and axes positions:
    aCols=float(aRes['layout'][1])
    aRows=float(aRes['layout'][0])
    aRW = 1.0 / aCols
    aRH = 1.0 / aRows
    if aKPar['topdown']:
        # we count backwards because we want the first frame top left:
        aRes['axes']=[plt.subplot(aRes['layout'][0],aRes['layout'][1], aRes['slicenum']-zz, frameon=False)  for zz in range(aRes['slicenum']) ]

        aRes['axpos'] = [[ zz % aCols / aCols,  (1.0-aRH) - int(zz/aRes['layout'][1]) /aRows,aRW, aRH] for zz in range(aRes['slicenum'])]
        for mm,xx in enumerate(aRes['axes']): xx.set_position(aRes['axpos'][mm], which='both')

    else:
        aRes['axes']=[plt.subplot(aRes['layout'][0],aRes['layout'][1], zz+1, frameon=False)  for zz in range(aRes['slicenum']) ]
        # axis position in relative Figure coordinates for each of the subplots:
        aRes['axpos'] = [[zz % aCols / aCols, int( zz / aRes['layout'][1]) / aRows, aRW, aRH] for zz in range(aRes['slicenum'])]
        for mm,xx in enumerate(aRes['axes']): xx.set_position(aRes['axpos'][mm], which='both')
    # --- reformat
    if aKPar['asnumpy']:
        aRes['axes'] = np.array([aRes['axes'][aRes['layout'][1]*ii:aRes['layout'][1]*(ii+1)] for ii in range(aRes['layout'][0])])

    # -- set axes background color:
    #if aKPar['facecolor']:
    #    for xx in aRes['axes']: xx.set_facecolor(aKPar['facecolor'])

    return aRes



def VisualizeNIISlice(fImg,fLabelmap, **keywords):
    """builds & saves a lightbox view of fRefImg, with optional overlay of labelmap
    unlike VisualizeNIIMultiSlice this renders only one plane at a time, chosen via the
    orient=1,2,3 keyword
    fImg: list (or single) image to be rendered (nibabel)
    update 2019-06-18: returns list of result filenames: aResFileList
    keywords:
        'log': None,  # logger object
        'verbose': False, # verbose flag
        'ROI': {}, # dict with ROI labelmap, colormap and display properties
        'percentileAutoWL':[0.05,0.95], # percentile of image intensity distribution to use for autoWL
        'WL': 'auto', # window & level (e.g.[100,200])or 'auto' for AutoWL
        'thresholdAutoWL': False, # apply percentileAutoWL to image thresholded at mean (exclude BG)
        'zoom': np.asarray([1.0,1.0]), # zoom levels for x & y axis, respectively
        'colormap': plt.cm.gray ,# colormap
        'olayimg': [],  # overlay image
        'olayalpha': 0.2,  # transparency of overlay image
        'olaycmap': [(0,0,0), (1,0,0), (0,1,0), (0,0,1), (1,1,0), (1,0,1), (0,1,1)], # overlay colormap
        'olaylabel': [], # specific labels to isolate
        'olayedge': False, # specific labels to isolate
        'olaygif': 0, # animation frames for animated gif
        'keepPNG': False, # flag to keep PNG image when generating gifs
        'gifQuantizer': 'wu', # method for colormap compression in gif
        'gifFPS': 1.5, # framerate for gif animation
        'titletext': '',  # image title/annotation text
        'subtitletext': '',  # image title/annotation text
        'subtitlesize': '',  # image title/annotation text
        'subtitlepos': [0.7,0.85],  # position of subtitle relative to figure
        'titlesize': 12,  # image title fontsize
        'titlecolor': 'yellow',  # image title color
        'titlepos': [0.1,0.85],  # position of title relative to figure
        'annotposslice': [.4, .05],
        'annotcolor': [0.8,0.8,0.1], #'cyan',  # color of image annotation
        'annotslice': 9, # fontsize for slice pos. annotation (0 to turn off)
        'annotsubtitle': 9,# fontsize for title
        'out': None ,# filename of output PNG
        'showfig': False, # if set, visualization is shown as window instead of saved to file
        'figuresize': None, # tuple with figure (width,height), None = autonp.
        'dpi': 100, # factor for global scaling of figure size
        'flip' : False,
        'rot' : False,
        'ijk': np.asarray([.5,.5,.5]), # relative position of control slices (image center)
        'ijkOffset' : np.asarray([0,0,0]), # additional offset for central slice pos
        'snum': 12, # number of slice planes around center ()
        'sdelta': 0, # offset in between slice planes (0= evenly spaced to image size)
        'orient': 2,  # slice orientation
        'columns': 4,  # number of columns, 0 for auto
        'padSlices': True,  #if True, do not reduce slicenum if content is less, instead pad with non-content slices
        'adjustAutoContentPercentile' : True # expand autoContent percentile if it yields less than snum slices
        'iterateAllContent': False , # flag to recursively process all slices if they don't fit on a single sheet
        'autoExtend': [] , # for recursive call: explicit list of slices, skip normal auto-content
        'bwmap': '' # filename root for backward mapping

    
     """

    # v 1.2:  extend to support multiple labelmaps and multiple, poossibly overlapping overlays. This requires changing the parameter data structure to isolate the ROI parameters in a dict (ROI). The labelmap and colormap are part of the ROI object

    import numpy as np

    # To ensure cross-platform compatibility we must specify the AGG backend BEFORE importing the pyplot libraries, else matplotlib will try to open gtk and hang when looking for a display
    # so all matplotlib import should use the block below:
    import matplotlib
    # -- avoid warning if backend was already set on previous import:
    import sys
    if not 'matplotlib.pyplot' in  list(sys.modules.keys()) : matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.ioff()

    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.colors import ListedColormap
    import scipy.ndimage
    #import imageio
    import os
    import shutil
    import copy
    import re

    import Plib_log
    import Plib_fileIO
    import Plib_nifti
    
    # ROI dict contains the following:
    #  fROI={ 'olayimg': [] # numpy labelmap image,
    # 'olayalpha': 0.2,  # transparency of overlay image,
    # 'olaycmap': [(0, 0, 0), (1, 0, 0), (0, 1, 0)],# overlay colormap,
    # 'olaylabel': [],  # specific labels to isolate,
    # 'olayedge': False,  # display outline (not area),
    # 'autocontent': True  } # use these labels for auto-content



    aParamSet={'log': None,  # logger object
               'verbose': False, # verbose flag
               'ROI': {}, # dict with ROI labelmap, colormap and display properties
               'percentileAutoWL':[0.05,0.95], # percentile of image intensity distribution to use for autoWL
               'WL': 'auto', # window & level (e.g.[100,200])or 'auto' for AutoWL
               'thresholdAutoWL': False, # apply percentileAutoWL to image thresholded at mean (exclude BG)
               'zoom': np.asarray([1.0,1.0]), # zoom levels for x & y axis, respectively
               'colormap': plt.cm.gray ,# colormap
               'olayimg': [],  # overlay image
               'olayalpha': 0.2,  # transparency of overlay image
               'olaycmap': [(0,0,0), (1,0,0), (0,1,0), (0,0,1), (1,1,0), (1,0,1), (0,1,1)], # overlay colormap
               'olaylabel': [], # specific labels to isolate
               'olayedge': False, # specific labels to isolate
               'olaygif': 0, # animation frames for animated gif
               'keepPNG': False, # flag to keep PNG image when generating gifs
               'gifQuantizer': 'wu', # method for colormap compression in gif
               'gifFPS': 1.5, # framerate for gif animation
               'titletext': '',  # image title/annotation text
               'subtitletext': '',  # image title/annotation text
               'subtitlesize': '',  # image title/annotation text
               'subtitlepos': [0.7,0.85],  # position of subtitle relative to figure
               'titlesize': 12,  # image title fontsize
               'titlecolor': 'yellow',  # image title color
               'titlepos': [0.1,0.85],  # position of title relative to figure
               'annotposslice': [.4, .05],
               'annotcolor': [0.8,0.8,0.1], #'cyan',  # color of image annotation
               'annotslice': 9, # fontsize for slice pos. annotation (0 to turn off)
               'annotsubtitle': 9,# fontsize for title
               'out': None ,# filename of output PNG
               'showfig': False, # if set, visualization is shown as window instead of saved to file
               'figuresize': None, # tuple with figure (width,height), None = autonp.
               'dpi': 100, # factor for global scaling of figure size
               'flip' : False,
               'rot' : False,
               'ijk': np.asarray([.5,.5,.5]), # relative position of control slices (image center)
               'ijkOffset' : np.asarray([0,0,0]), # additional offset for central slice pos
               'snum': 12, # number of slice planes around center ()
               'sdelta': 0, # offset in between slice planes (0= evenly spaced to image size)
               'orient': 2,  # slice orientation
               'columns': 4,  # number of columns, 0 for auto
               'padSlices': True,  # if True, do not reduce slicenum if content is less, instead pad with non-content slices
               'adjustAutoContentPercentile': True ,# adjust lower autoContent percentile if it yields < snum
               }
    if keywords:
       for xx in keywords: aParamSet[xx]=keywords[xx]

    aParamSet['olayimg'] = fLabelmap

    # ----------- build colormap:
    # overlay color is defined via aParamSet['olaycmap'], including (optional) alpha values for each color
    # DEPRECATED: colormaps are now stored indiv. within each ROI struct, the global aParamSet['olaycmap'] is no longer used
    aOlayCMBuf = np.array(aParamSet['olaycmap'], np.float32)
    if np.any(aParamSet['olayimg']):
        if np.max(aOlayCMBuf)>1: aOlayCMBuf=aOlayCMBuf/np.max(aOlayCMBuf)
        # if colormap does not have an alpha channel, we add one:
        if aOlayCMBuf.shape[1]<4: aOlayCMBuf=np.append(aOlayCMBuf, aParamSet['olayalpha']*np.ones((aOlayCMBuf.shape[0],1),np.float32),axis=1)

    # ----------- image header & data
    # for content & W&L we use the first in the list
    if isinstance(fImg, list):  aListOfRefImg=fImg
    else: aListOfRefImg=[fImg]

    fRefImg=aListOfRefImg[0]
    aImgHdr = fRefImg.header
    aImgData= MPlib_Nifti.GetNiftiDataAsNumpy(fRefImg)
    #aVox2RAS=aImgHdr.get_qform()
    aImgSize=np.append(np.asarray(fRefImg.shape),1)
    aResFileList=[] # this will contain the list of all  output images created (png and/or gifs)
    # ----------- find the image content
    # options for locating the image center (based on intensity distribution or absolute coords. etc.)
    # aParamSet['ijk'] == 'object' : chooses center of gravity
    # aParamSet['ijk'] == 'intensity' : chooses peak intensity sum
    # aParamSet['ijk'] == ijk with ijk<1 : relative to image size
    # aParamSet['ijk'] == ijk with ijk>=1 : absoulte slice position

    aImgCenter=[]
    if isinstance(aParamSet['ijk'],str):
        if 'intensity' in aParamSet['ijk']: # peak intensity
            aProj=[(1,1),(2,0),(0,0)] # projection dimensions
            aSEnergy=[ np.sum(np.sum(aImgData,xx[0]),xx[1]) for xx in aProj]
            aImgCenter=[np.argmax(xx) for xx in aSEnergy]
            Plib_log.logMsg(aParamSet['log'],"Slice location as max. of image intensity: %s" %(str(aImgCenter)),'info')

        if 'object' in aParamSet['ijk']: # center of object
            aBGThresh=np.mean(aImgData) # separate object from background
            aImgCenter=np.median(np.argwhere(aImgData>aBGThresh),0)
            Plib_log.logMsg(aParamSet['log'],"Slice location as object centroid: %s" %(str(aImgCenter)),'info')
    else:
        if max(aParamSet['ijk'])<1: # relative coordinates
            aImgCenter=np.round(aParamSet['ijk']*aImgSize[:3])
            Plib_log.logMsg(aParamSet['log'],"Slice location as relaive coordinates: %s -> %s" %(str(aParamSet['ijk']), str(aImgCenter)),'info')
        else:
            aImgCenter=aParamSet['ijk'] # absolute coordinates
            Plib_log.logMsg(aParamSet['log'],"Slice location as absolute coordinates:  %s" %(str(aImgCenter)),'info')

    if not np.any(aImgCenter): # geometry center as default
        aImgCenter=np.round([.5,.5,.5]*aImgSize[:3])
        Plib_log.logMsg(aParamSet['log'],"no valid ijk option found. Choosing image center:  %s" %(str(aImgCenter)),'warning')


    # ----------- apply image center offset
    aCenterOffset = np.asarray(aParamSet['ijkOffset'])

    if all(aCenterOffset<1): aCenteWLrOffset=np.round(aCenterOffset*aImgSize[:3]) # values <1 are interpreted as fractions of image size
    aImgCenter += aCenterOffset
    if sum(aCenterOffset)>0: Plib_log.logMsg(aParamSet['log'], "additional offset to:  %s" % (str(aImgCenter)), 'info')

    # ----------- image annotation of chosen slice location
    aLabelRoot=['x=%.1f','y=%.1f','z=%.1f'] # only one is used, based on aParamSet['orient'] index

    # for snum>1 we add additional planes in each direction, spaced according to sdelta
    # we have from 0:aImgCenter and from aImgCenter:aImgSize
    if aParamSet['sdelta']==0: aDeltaScale=1.0/(aParamSet['snum']+1)
    else: aDeltaScale=aParamSet['sdelta']

    # ----------- determine slice spacing/delta
    aSliceDelta=aDeltaScale*aImgSize[:3]
    aOffsetNum=np.floor(aParamSet['snum']/2)
    aOffsetStart=aImgCenter-aOffsetNum*aSliceDelta
    aPlane=[(1,2),(0,2),(0,1)]
    # aAspectBuf ensures correct display for anisotropic voxel sizes.
    aAspectBuf=[ aImgHdr['pixdim'][1+xx[1]]/aImgHdr['pixdim'][1+xx[0]] for xx in aPlane]

    Plib_log.logMsg(aParamSet['log'],"%i slices with delta %i,%i,%i" %(aParamSet['snum'], aSliceDelta[0],aSliceDelta[1],aSliceDelta[2] ),'info')

    # ----------- determine aspect ratio based on voxel size:
    Plib_log.logMsg(aParamSet['log'],"Aspect ratio from voxel size:  %s" %(str(aAspectBuf)),'info')

    # ----------- determine window & level:
    # aParamSet['WL'] == 'auto' : sets WL automatically based on histogram percentiles specified in aParamSet['percentileAutoWL']. Note that percentiles are given in %, NOT fractions, e.g. [5,95]
    # otherwise aParamSet['WL'] = [ min, max ]
    if 'auto' in aParamSet['WL']:
            aImgData= MPlib_Nifti.GetNiftiDataAsNumpy(fRefImg)

            if aParamSet['thresholdAutoWL']:
                # exclude background from percentile metric:
                aLow = np.percentile(aImgData, aParamSet['percentileAutoWL'][0])
                aBGThresh=np.mean(aImgData) # estimate mean of entire image as BG threshold
                aHigh=np.percentile(aImgData[aImgData>aBGThresh], aParamSet['percentileAutoWL'][1])
                aCLim = [aLow, aHigh]
                Plib_log.logMsg(aParamSet['log'],"Auto W&L with percentile range %s and background threshold %.1f:   -> min,max=%s" %(str(aParamSet['percentileAutoWL']),aBGThresh,str(aCLim) ),'info')

            else:
                aCLim=np.percentile(aImgData, aParamSet['percentileAutoWL'])
                Plib_log.logMsg(aParamSet['log'],"Auto W&L with percentile range %s -> min,max=%s" %(str(aParamSet['percentileAutoWL']),str(aCLim) ),'info')


    else: # interpret aParamSet['WL'] directly as [min,max]
        aCLim=aParamSet['WL']
        aWLcorr=[np.diff(aCLim)[0],np.sum(aCLim)/2]
        Plib_log.logMsg(aParamSet['log'],"Manual W&L: min,max=%s. Corresponds to W&L = %s" %(str(aCLim),str(aWLcorr) ),'info')

    # ----------- determine plane-specific (axial, sagittal, coronal) parameters :
    aLabelRoot=['x=%.f','y=%.f','z=%.f']
    aLabelRoot=aLabelRoot[aParamSet['orient']]
    aSliceDelta = aSliceDelta[aParamSet['orient']]
    aOffsetStart = aOffsetStart[aParamSet['orient']]
    aSliceNumMax=aImgSize[aParamSet['orient']]-1
    aAspectBuf = aAspectBuf[aParamSet['orient']]

    # ----------- result filename
    # if an animated gif is requested, the filename is changed automatcially
    aPNGOutName=aParamSet['out']
    if aParamSet['bwmap']: aNNFrames=1
    else: aNNFrames=max([aParamSet['olaygif'],1])
    
    aGifFrame=[] # will hold the gif animation frames
    aTmpFrameNameList=[] # will hold the names of the tmp  rame png files

    # ------------  precalculate slice positions
    aSliceJIKLUT=[ np.minimum(np.maximum(np.round(aOffsetStart + zz * aSliceDelta), 0), aSliceNumMax) for zz in range(aParamSet['snum'])]
    aSliceNum=aParamSet['snum']
    # ------------  preprocess label images
    for aROI in aParamSet['ROI']:
        # isolate indiv, labels. Labelmap is rebuild with labels in list renumbered to values 1,2,3... etc.
        if len(aParamSet['ROI'][aROI]['olaylabel']) > 0:
            Plib_log.logMsg(aParamSet['log'],
                             "ROI '%s': extracting labels: %s" % (aROI, str(aParamSet['ROI'][aROI]['olaylabel'])), 'info')
            # ROI image is passed by ref., so we must not modify, i.e. make a copy (aOlayImgBuf):
            aUU=np.unique(aParamSet['ROI'][aROI]['olayimg'])
            ['olaylabel']
            aParamSet['ROI'][aROI]['olaybuf'] = np.zeros(aParamSet['ROI'][aROI]['olayimg'].shape).astype(np.int16)
            for ii, xx in enumerate(aParamSet['ROI'][aROI]['olaylabel']):
                aParamSet['ROI'][aROI]['olaybuf'][aParamSet['ROI'][aROI]['olayimg'] == xx] = 1 + ii
        else:
            aParamSet['ROI'][aROI]['olaybuf'] = np.copy(aParamSet['ROI'][aROI]['olayimg'])

   
   
    # ------------ AutoContent:
    # select slices based on overlay map voxel counts, i.e. slices with voxel counts in user-defined percentile range.
    # Note that if multiple labels are rendered simultaneously, the voxelcount will be a sum of both labels.
    # if we have multiple ROIs (labelmaps) we combine the auto content findings
    aROIListSorted=list(aParamSet['ROI'].keys())
    aROIListSorted.sort()
    ai11=np.array(aSliceJIKLUT,dtype=np.uint16)
    if len(aParamSet['autoExtend'])>0:
        ai11=np.array(aParamSet['autoExtend']).astype(np.uint16)
        aLogStr=list2Range(ai11,asString=True)
        Plib_log.logMsg(aParamSet['log'], "auto-content extension : %s" % (aLogStr), 'info')
    else:
        if  aParamSet['ROI']:

            ai11=[] # cumulative list of autocontent slices
            # mod. 17.9.18: flag for including/excluding ROI to autocontent
            # we filter the ROIList based on inclusion flag:
            # aROIListSorted=[xx for xx in aROIListSorted if aParamSet['ROI'][xx]['includeInAutoContent']]

            for aROI in aROIListSorted:
                if len(aParamSet['ROI'][aROI]['autocontent'])<2: continue # this should be a vector with percentiles

                # isolate indiv, labels. Labelmap is rebuild with labels in list renumbered to values 1,2,3... etc.
                if len(aParamSet['ROI'][aROI]['olaylabel']) > 0:
                    Plib_log.logMsg(aParamSet['log'], "ROI %s extracting labels: %s" % (aROI,str(aParamSet['ROI'][aROI]['olaylabel'])), 'info')
                    # ROI image is passed by ref., so we must not modify, i.e. make a copy (aOlayImgBuf):
                    aOlayImgBuf = np.zeros( aParamSet['ROI'][aROI]['olayimg'].shape).astype(np.int16)
                    for ii, xx in enumerate(aParamSet['ROI'][aROI]['olaylabel']):
                        aOlayImgBuf[aParamSet['ROI'][aROI]['olayimg'] == xx] = 1 + ii
                else:
                    aOlayImgBuf = aParamSet['ROI'][aROI]['olayimg']

                # find all slices with label content
                aLblSet = np.unique(aOlayImgBuf)[1:] # all unique labels as histogram bin edges
                # -- catch event of empty set: nothing to display
                if len(aLblSet)<10: aLogStr='%i labels found: %s' %(len(aLblSet), str(aLblSet) )
                else: aLogStr='%i labels found (range %i-%i)' %(len(aLblSet),min(aLblSet),max(aLblSet))
                Plib_log.logMsg(aParamSet['log'], "ROI %s for auto content:  %s" %(aROI, aLogStr), 'info')
                if len(aLblSet)<1:
                    Plib_log.logMsg(aParamSet['log'], "     auto content: empty set. No matching  slices. skipping. " , 'info')
                    continue

                aLblSet = np.append(aLblSet, aLblSet[-1] + 1) # add rightmost bin edge
                if aParamSet['orient'] == 0: aLblCount = np.array([np.sum(np.histogram(aOlayImgBuf[gg, :, :],aLblSet)[0]) for gg in range(aOlayImgBuf.shape[0]) ])
                if aParamSet['orient'] == 1: aLblCount = np.array([np.sum(np.histogram(aOlayImgBuf[:, gg, :],aLblSet)[0]) for gg in range(aOlayImgBuf.shape[1]) ])
                if aParamSet['orient'] == 2: aLblCount = np.array( [np.sum(np.histogram(aOlayImgBuf[:, :, gg],aLblSet)[0]) for gg in range(aOlayImgBuf.shape[2]) ])

                # to make percentiles intuitive (for label content), we filter the slices with zero content
                aLowPercentile = aParamSet['ROI'][aROI]['autocontent'][0]
                aHighPercentile = aParamSet['ROI'][aROI]['autocontent'][1]
                if aLowPercentile==0 and aHighPercentile==0:
                    Plib_log.logMsg(aParamSet['log'], "   auto content: percentile 0,0: excluding ROI '%s' from auto-content" %(aROI) ,'info' )
                    ai00=[]
                else:
                    # ---- iteratively adjust lower percentile bound to get at least requested number of slices:
                    ai00=[]
                    aRepeat = True
                    aContentThresh=np.percentile(aLblCount[aLblCount>0],[aLowPercentile,aHighPercentile]) # upper and lower threshold

                    while len(ai00)<aParamSet['snum'] and aLowPercentile>0.001 and aRepeat:
                        aContentThresh=np.percentile(aLblCount[aLblCount>0],[aLowPercentile,aHighPercentile]) # upper and lower threshold
                        ai00=np.nonzero(np.logical_and(aLblCount>=aContentThresh[0] , aLblCount<=aContentThresh[1] ))[0]
                        aLowPercentile *= 0.9
                        aHighPercentile = min( 100.0, 1.1* aHighPercentile)
                        aRepeat = aParamSet['adjustAutoContentPercentile']
                    aLowPercentile /= 0.9
                    #aHighPercentile /= 1.1
                    if aLowPercentile < aParamSet['ROI'][aROI]['autocontent'][0] or aHighPercentile > aParamSet['ROI'][aROI]['autocontent'][1]:
                        Plib_log.logMsg(aParamSet['log'], "   auto content: adjusted percentiles from (%.2f,%.2f) to (%.2f,%.2f) to get %i slices."
                                         %(aParamSet['ROI'][aROI]['autocontent'][0],aParamSet['ROI'][aROI]['autocontent'][1],
                                           aLowPercentile ,aHighPercentile, len(ai00)) ,'info' )

                    # auto content per-object reduction
                    if 'uniqueObjectsOnly' in aParamSet['ROI'][aROI] and aParamSet['ROI'][aROI]['uniqueObjectsOnly']:
                        # aLblSet = all the unique labels represented
                        # we want all objects represented, but no duplicates. If an object is present on multiple slices
                        # we only keep the one where the object is largest
                        #for xx in aLblSet
                        aLblHist=np.zeros((len(aLblSet)-1,len(ai00) ))
                        aHH=[ np.histogram(aOlayImgBuf[:,:,gg],aLblSet) for gg in ai00]

                        for mm, gg in enumerate(ai00): aLblHist[:, mm] = np.histogram(aOlayImgBuf[:, :, gg], aLblSet)[0]
                        ai00=ai00[np.argmax(aLblHist, 1) ]# keep only the ones with highest count
                        # adjust layout format
                        aFigAspect = aParamSet['figuresize'][0] / float(aParamSet['figuresize'][1])
                        aSliceNum2=len(ai00)
                        aColumnsActual=np.round(np.sqrt(aSliceNum2)*aFigAspect)
                        aNNrows=np.ceil(aSliceNum2/float(aColumnsActual))

                    ai11=np.concatenate((ai11,ai00)).astype(np.uint16)
                    Plib_log.logMsg(aParamSet['log'], "   auto content: %.f-%.f %% voxel count percentiles: %.f-%.f: yields %i slices"
                                     % (aParamSet['ROI'][aROI]['autocontent'][0], aParamSet['ROI'][aROI]['autocontent'][1], aContentThresh[0],  aContentThresh[1],len(ai00)), 'info')

    # --- match against requested slice num:
    ai11 = np.array(sorted(list(set(ai11)))).astype(np.uint16)
    aSliceNum=np.min([len(ai11),aParamSet['snum']])
    aiRed=np.round(np.linspace(0, len(ai11) - 1, aSliceNum)).astype(np.uint16)
    if len(aiRed)<1 :
        if aParamSet['padSlices']:
            ai11=[int(aImgData.shape[aParamSet['orient']]/2)]
            aSliceNum=1
        else:
            Plib_log.logMsg(aParamSet['log'], "auto content: found no slices with valid content. Returning w/o creating image." , 'info')
            return aResFileList
    if aParamSet['padSlices'] and aSliceNum < aParamSet['snum']:
        Plib_log.logMsg(aParamSet['log'], "auto content: only %i of requested %i slices found; padding..."
                         %(aSliceNum , aParamSet['snum']) , 'info')
        # --- fill gaps in the current slice list to fill up to the requested number of slices
        ai11 = MPlib_Image.fillGaps(ai11, aParamSet['snum']-aSliceNum , min=0, max=aImgData.shape[aParamSet['orient']]-1).astype(np.uint16)
        aiRed = range(len(ai11))
        aSliceNum = len(ai11)

    aSliceJIKLUT=ai11[aiRed].astype(np.uint16)
    aSliceJIKLUT.sort()
    aLogStr=list2Range(aSliceJIKLUT,asString=True)
    if len(aLogStr)>50: aLogStr=aLogStr[:11]+'...'+aLogStr[-11:]
    Plib_log.logMsg(aParamSet['log'], "auto content: found %i slices. selected %i: %s" % ( len(ai11),aSliceNum,aLogStr ), 'info')


    # ------------ set up figure & plot axes

    # ----------- number of rows = total number / columns:
    aSliceNumActual=min(aParamSet['snum'], aSliceNum)
    if aSliceNumActual<aParamSet['snum']:
        # adjust the column number to match the aspect ratio
        aFigAspect=aParamSet['figuresize'][0]/float(aParamSet['figuresize'][1])
        aColumnsActual=min(aParamSet['columns'],np.round(np.sqrt(aSliceNumActual)*aFigAspect))
        Plib_log.logMsg(aParamSet['log'], "adjusting columns to %i to account for reduced slices" % (aColumnsActual), 'info')
    else: aColumnsActual=aParamSet['columns']
    aNNrows=int(np.ceil(aSliceNumActual/float(aColumnsActual)))
    aColumnsActual=int(aColumnsActual)

    # ----------- determine figure size, if not specified
    if not aParamSet['figuresize']: aParamSet['figuresize']=(aColumnsActual,aNNrows)
    Plib_log.logMsg(aParamSet['log'], "setting up figure %i x %i for %i slices" % (aColumnsActual,aNNrows,aSliceNumActual), 'info')

    # ----------- setup figure window & subplot axes
    aPaxPar={ 'size': aParamSet['figuresize'],  'layout': [aNNrows,aColumnsActual], 'topdown': True, 'facecolor': 'black' , 'margin': [0,0]  }
    aFig = GetFigureAxes(**aPaxPar)
    aPlotAxes=aFig['axes']
    aAxisPos=aFig['axpos']
    fig=aFig['fig']


    # ------------ loop over animation frames (=1 unless GIF with >1 animation frames)
    for kk in range(aNNFrames):
        
        # if we have >1 refimages, we cycle through as frames proceed:
        aiCycleImg=kk % len(aListOfRefImg)
        aImgData=Plib_nifti.GetNiftiDataAsNumpy(aListOfRefImg[aiCycleImg])
        
        if aNNFrames > 1:
            aPNGOutName = aParamSet['out'] + 'gif%02d' % (kk) + '.png'
        else:  aPNGOutName = aParamSet['out']
        
        aOlaySliceBuf=[]

        # ------------ loop over slice positions
        for zz in range(aSliceNum):
            aSliceJIK=aSliceJIKLUT[zz]
            # --- image annotation of chosen slice location
            aAxisIntersectString=aLabelRoot %(aSliceJIK)
            # --- extract slices from image volume
            if aParamSet['orient'] == 0: aSliceBuf= aImgData[aSliceJIK,:,:]
            if aParamSet['orient'] == 1: aSliceBuf = aImgData[:,aSliceJIK, :]
            if aParamSet['orient'] == 2: aSliceBuf = aImgData[:,:,aSliceJIK]

            # --- optional: flip slices
            if aParamSet['flip']: aSliceBuf=aSliceBuf.T


            # ------------ draw original image
            xx=aPlotAxes[zz]
            # clearing the axes removes everything, including annnotations. We do this for each frame, because overlays other than images, such as contours, will stay in the buffer and accumulate over frames.
            xx.clear()
            
            # -- bwmap has no bg image, only the pure labels
            if aParamSet['bwmap']:
                pass
            else:
                if aParamSet['flip']: xx.imshow(aSliceBuf,cmap=aParamSet['colormap'],aspect=aAspectBuf,origin='lower',clim=aCLim)
                else: xx.imshow(aSliceBuf,cmap=aParamSet['colormap'],aspect=1.0/aAspectBuf,clim=aCLim) #,
                        #  origin='lower'

            for aROI in aParamSet['ROI']:
                if 'use' in aParamSet['ROI'][aROI] and not aParamSet['ROI'][aROI]['use']:
                    Plib_log.logMsg(aParamSet['log'],"ROI %s disabled, skipping." %(aROI),'info')
                    continue
                if 'skip' in aParamSet['ROI'][aROI] and aParamSet['ROI'][aROI]['skip']>0 and zz%aParamSet['ROI'][aROI]['skip']==0:
                    Plib_log.logMsg(aParamSet['log'],"skipping ROI %s on slice %i" %(aROI,zz),'info')
                    continue
                # ROI-specific colormap adjusted for frame #
                aOlayCMBuf=np.copy(aParamSet['ROI'][aROI]['olaycmap'])
                if aNNFrames>1 and not aParamSet['ROI'][aROI]['LabelStatic'] and not aParamSet['bwmap']:
                    aOlayCMBuf[:, 3] = (1.0 - float(kk) / float(aNNFrames - 1)) * aOlayCMBuf[:,  3]  # scale down to 0 in last frame

                # -- build the colormaps with current alpha (aOlayCMBuf is built above)
                aOlayCMap = LinearSegmentedColormap.from_list('MyCMap', aOlayCMBuf, len(aOlayCMBuf))
                
                if aParamSet['orient'] == 0:
                    aOlaySliceBuf =  aParamSet['ROI'][aROI]['olaybuf'] [aSliceJIK, :, :]
                if aParamSet['orient'] == 1:
                    aOlaySliceBuf =  aParamSet['ROI'][aROI]['olaybuf'] [:, aSliceJIK, :]
                if aParamSet['orient'] == 2:
                    aOlaySliceBuf =  aParamSet['ROI'][aROI]['olaybuf'] [:, :, aSliceJIK]
                
                if aParamSet['flip']: aOlaySliceBuf = aOlaySliceBuf.T

                if 'AnnotateObj' in aParamSet['ROI'][aROI] and aParamSet['ROI'][aROI]['AnnotateObj']:
                    aOlayCMap2 = aOlayCMBuf # LinearSegmentedColormap.from_list('MyCMap', aTmpCmap, len(aTmpCmap))
                    # if label X is present on this slice, we determine its centroid and annotate the label value
                    # in the corrsponding color
                    aLabelsToAnnotate=np.unique(aOlaySliceBuf)
                    aLabelsToAnnotate.sort()
                    if aLabelsToAnnotate[0]==0: aLabelsToAnnotate=aLabelsToAnnotate[1:]
                    if len(aLabelsToAnnotate)<1: break #  NO labels in this slice"
                    aLabelAnnotOffset=np.array((-3,3))
                    for yy in aLabelsToAnnotate:
                        # ToDo: zoom adjustment: any aParamSet['zoom'] will cause the relative coords to shift, since this assumes the full FOV
                        aRightBorder=np.max(np.argwhere(aOlaySliceBuf==yy),0)
                        aCentroid=np.median(np.argwhere(aOlaySliceBuf==yy),0)
                        aNorm=np.array(aOlaySliceBuf.shape) # * aParamSet['zoom']
                        #print ("aNorm = ", aOlaySliceBuf.shape,aNorm)
                        #print ("aCentroid = ", aCentroid)
                        #print ("xx.get_xlim(), xx.get_ylim() = ", xx.get_xlim(), xx.get_ylim())
                        aXLim=np.array([xx.get_xlim(),xx.get_ylim() ]).astype(np.float)
                        # to keep the zoom centered we need to shift by half the change in the upper limit:
                        aShift=np.array([0.125,0.15])*np.array([  aXLim[0][1]/aParamSet['zoom'][0]-aXLim[0][1],aXLim[1][1]/aParamSet['zoom'][1]-aXLim[1][1]])/ aNorm
                        #print ("aShift = ", aShift)

                        aLabelAnnotPos= aShift+(aLabelAnnotOffset+np.array((aRightBorder[0],aCentroid[1]))) / aNorm
                        #print ("aLabelAnnotPos = ", aLabelAnnotPos)

                        aLabelAnnotPos=[aLabelAnnotPos[1],aLabelAnnotPos[0]]
                        aLblAnnotColor=aOlayCMBuf[yy,:]
                        xx.annotate(str(yy), xy=aLabelAnnotPos, xycoords='axes fraction',
                                    fontsize=aParamSet['ROI'][aROI]['AnnotateObj'], color=aLblAnnotColor[:3])



                if aParamSet['bwmap']:
                    if aParamSet['flip']:
                            xx.imshow(aOlaySliceBuf, aspect=aAspectBuf, origin='lower',cmap=aOlayCMap2,norm=None,vmin=0,vmax=aNNC,filternorm=False,interpolation='nearest')
                    else:
                            xx.imshow(aOlaySliceBuf, aspect=1.0 / aAspectBuf,cmap=aOlayCMap2,norm=None,vmin=0,vmax=aNNC,filternorm=False,interpolation='nearest')
                else:
                    # ------------ draw overlay image (optional)
                    # the transparency is handled via the alpha channel in the colormap, which below is sampled
                    # to produce an RGBA image.
                    if aParamSet['ROI'][aROI]['olayedge']:
                        
                        for yy in np.unique(aOlaySliceBuf)[1:]: # contour needs to draw each level/color separately
                            aTmpCmap=np.copy(aOlayCMBuf )
                            aTmpCmap[0,:]=aTmpCmap[yy,:]
                            aOlayCMap2 = LinearSegmentedColormap.from_list('MyCMap', aTmpCmap, len(aTmpCmap))

                            xx.contour(aOlaySliceBuf==yy,levels=[0],antialiased=True,linewidths=aParamSet['ROI'][aROI]['EdgeWidth'],cmap=aOlayCMap2)
                    else:
                        # --- build RGBA:
                        aOLayRGBA = aOlayCMap (aOlaySliceBuf)
                        if aParamSet['flip']:
                            xx.imshow(aOLayRGBA, aspect=aAspectBuf, origin='lower')
                        else:
                            xx.imshow(aOLayRGBA, aspect=1.0 / aAspectBuf)  # origin='lower' , clim=aCLim


            # ------------ slice annotations etc.
            xx.axis('off')  # clear x- and y-axes
            #if kk<4: # do zoom only once for gif frames, unless the axes are cleared (see above). clearing axes circumvents a buffer persistence for the contour plot
            aXLim=np.array([xx.get_xlim(),xx.get_ylim() ]).astype(np.float)
            # to keep the zoom centered we need to shift by half the change in the upper limit:
            aShift=np.array([ aXLim[0][1]/aParamSet['zoom'][0]-aXLim[0][1], aXLim[1][1]/aParamSet['zoom'][1]-aXLim[1][1]])
            xx.set_xlim(aXLim[0]/aParamSet['zoom'][0]-aShift/2)
            xx.set_ylim(aXLim[1]/aParamSet['zoom'][1]-aShift/2)
            if aParamSet['annotslice']>0 :# and kk<4: # annotations only once unless axes are cleared
                xx.annotate(aAxisIntersectString,xy=aParamSet['annotposslice'], xycoords='axes fraction',fontsize=aParamSet['annotslice'],color=aParamSet['annotcolor'])
            if aParamSet['rot']: xx.invert_yaxis()
            else: pass
            # set axis position explicitly to avoid margins:
            # we have aNNrows x  aColumnsActual =  aSliceNumActual, index zz
            # so the relative figure position would be 1/zz
            xx.set_position(aAxisPos[zz], which='both')

        if aParamSet['annottitle']>0: # and kk<1
            # if we have a list of refimages, we expect the title to be a list of same length:
            if isinstance(aParamSet['titletext'],list): aTitleText=aParamSet['titletext'][aiCycleImg]
            else: aTitleText=aParamSet['titletext']
            xx.annotate(aTitleText,xy=aParamSet['titlepos'], xycoords='figure fraction',fontsize=aParamSet['annottitle'],color=aParamSet['annotcolor'])
        if len(aParamSet['subtitletext'])>0  and aParamSet['annotsubtitle']>0: # and kk<1
            # if we have a list of refimages, we expect the title to be a list of same length:
            if isinstance(aParamSet['subtitletext'],list): aSubTitleText=aParamSet['subtitletext'][aiCycleImg]
            else: aSubTitleText=aParamSet['subtitletext']
            xx.annotate(aSubTitleText,xy=aParamSet['subtitlepos'], xycoords='figure fraction',fontsize=aParamSet['annotsubtitle'],color=aParamSet['annotcolor'])

        # --- legend: if addToLegend is checked within the ROI, then the ROI name is listed next to subtitle in the same color
        aLegendRequests=np.asarray([aParamSet['ROI'][aROI]['addToLegend'] for aROI in aParamSet['ROI'] if 'addToLegend' in aParamSet['ROI'][aROI]])
        aLegendSpacing=0.5/float(1+sum(aLegendRequests))
        aPosCounter=0
        for aROI in sorted(aParamSet['ROI']):
            if 'addToLegend' in aParamSet['ROI'][aROI] and aParamSet['ROI'][aROI]['addToLegend']:
                aPosCounter+=1
                aLegendPos=copy.copy(aParamSet['subtitlepos'])
                aLegendPos[0]-=float(aPosCounter+1)*aLegendSpacing
                xx.annotate(aROI,xy=aLegendPos, xycoords='figure fraction',fontsize=aParamSet['annotsubtitle'],color=aParamSet['ROI'][aROI]['LabelColors'])

        # ------------ save as PNG image
        # if an animated gif is requested, the PNG is read back
        #plt.tight_layout(pad=-5, w_pad=-5, h_pad=-5)


        Plib_log.logMsg(aParamSet['log'],"saving PNG (%i dpi) as %s" %(aParamSet['dpi'],aPNGOutName),'info')
        plt.savefig(aPNGOutName,dpi=aParamSet['dpi'], bbox_inches='tight',facecolor=fig.get_facecolor(), edgecolor='none')
        if aNNFrames > 1:
            import imageio
            aGifFrame.append( imageio.imread(aPNGOutName)) # read PNG back in
        aTmpFrameNameList.append(aPNGOutName)

    # ------------ build animated gif
    if aNNFrames > 1 and not aParamSet['bwmap']:
        aGifName=Plib_fileIO.replaceFileExtension(aParamSet['out'], '.gif')
        Plib_log.logMsg(aParamSet['log'], "building animated GIF as %s" % (aGifName), 'info')
        GIFbuild2(aTmpFrameNameList,aGifName, gifFPS=aParamSet['gifFPS'], gifQuantizer=aParamSet['gifQuantizer'], log=aParamSet['log'])
        # update 2019-06-19: deprecated GIFbuild via imageio/freeimage
        #GIFbuild(aGifFrame,aGifName, gifFPS=aParamSet['gifFPS'], gifQuantizer=aParamSet['gifQuantizer'], log=aParamSet['log'])
        aResFileList.append(aGifName)
        # imageio.mimsave(aGifName, aGifFrame, 'GIF-FI', fps=aParamSet['gifFPS'], quantizer=aParamSet['gifQuantizer'])

        if aParamSet['keepPNG']:
            shutil.move(aTmpFrameNameList[0], aParamSet['out'])  # keep 1st of series
            aTmpFrameNameList = aTmpFrameNameList[1:]  # delete the rest
            aResFileList.append(aParamSet['out'])
        for xx in aTmpFrameNameList: os.remove(xx)
    else: aResFileList.append(aParamSet['out'])

    # ------------ show figure (for debugging only)
    # NOTE this will halt execution until figure window is closed
    #if aParamSet['showfig']:
    #    Plib_log.logMsg(aParamSet['log'],"Displaying figure. CLOSE WINDOW TO CONTINUE EXECUTION",'info')
    #    plt.show()

    # plotlib figures are retained until closed
    plt.clf()
    plt.close(fig) # needed to close figure window and remove reference from state-machine for garbage collection
    #plt.gcf()  # garbage collect figure object

    return aResFileList # return list of files generated


def GIFbuild2(fFrameFileList, fGIFOutName, **keywords):
    """builds animated gif from a list of existing frame images (PNG) via PIL exclusively (no imageio/freeimage dependency)

        keywords:
            log: logger object
            gifFPS: frames-per second speed of animation
            gifQuantizer: quantizer algorithm for compressing the colormap : wu or nq. Default='wu'
            RemoveOrigFrames: flag to remove the input fFrameFileList files upon creating the gof. Default=False
      """
    from PIL import Image
    import os

    fPP = {'log': None,  # logger object
           'gifFPS': 2,  # frames-per-second
           'RemoveOrigFrames': False  # flag to delete input frame images
           }

    if keywords:
        for xx in keywords: fPP[xx] = keywords[xx]

    if not fGIFOutName:
        fGIFOutName = Plib_fileIO.replaceFileExtension(fFrameFileList[0], '.gif')
    loopCount = 0
    Plib_Log.logMsg(fPP['log'], "building animated GIF (loopcount=%i) of %i frames as %s" % (
    loopCount, len(fFrameFileList), fGIFOutName), 'info')
    # http://effbot.org/imagingbook/image.htm
    # dither=. Controls dithering. The default is FLOYDSTEINBERG, which distributes errors to neighboring pixels. To disable dithering, use NONE.

    aFrameList = [Image.open(xx) for xx in fFrameFileList]
    aFrameList[0].save(fGIFOutName, save_all=True, append_images=aFrameList[1:], duration=1000.0 / float(fPP['gifFPS']),
                       loop=loopCount)
    # aFrameList2=[xx.convert("P", palette=Image.ADAPTIVE, colors=256,dither=None) for xx in aFrameList]
    # aFrameList2[0].save(fGIFOutName+'adaptive.gif', save_all=True, append_images=aFrameList[1:], duration=1000.0/float(fPP['gifFPS']), loop=1)

    if fPP['RemoveOrigFrames']:
        for xx in fFrameFileList: os.remove(xx)

def getDatatype(aInputFileName):
    """return NIFTI image datatype string"""
    aImg = Plib_fileIO.readNifti(aInputFileName)
    aHdr = aImg.header
    aDatatype = aHdr['datatype']

def NiftiDataType(fNewTypeString,matchtype='contain',log=None):
    """given a generic type string, returns matching NIFTI datatype and bitpix fields

    keywords:
        match=dtnum will match for the datatype code instead of string (e.g. when copying from another image)
    # returns tuple with [1]= bitpix, [2]=NIFTI datatype,
    LUT as tuples (names1, NIFTI DT_NAME, bitpix, NIFTI datatype code)
    # e.g.          aHdr = aImg.header
    #               aRawHdr is a dictionary, so we can edit directly:
    #               aRawHdr = aHdr.structarr
    #               aNewType=NiftiDataType(fNewTypeString,matchtype=fMatchType, log=fLogger)
    #               aRawHdr['datatype']=aNewType[2]
    #               aRawHdr['bitpix']=8*aNewType[1] # table has bytes per voxel.
    last entry in LUT string is Slicer/BRAINS type compatible
    """

    aTypeLUT=[('int8,char,DT_INT8,NIFTI_TYPE_INT8', 1, 256,None),  # /! signed char. /
              ('uint8,uchar,DT_UINT8,NIFTI_TYPE_UINT8', 1, 2,'uchar'),  # /! unsigned char. /
              ('uint8,boolean,DT_UINT8,NIFTI_TYPE_UINT8' ,1,2,'uchar'),  #/! boolean as unsigned char. /
              ('int16,short,DT_INT16,NIFTI_TYPE_INT16',     2,4,'short'),  #/! signed short. /
              ('int32,DT_INT32,NIFTI_TYPE_INT32'     ,4,8,'int'),  #/! signed int. /
              ('float,float32,DT_FLOAT32,NIFTI_TYPE_FLOAT32'    ,4,16,'float'),  #/! 32 bit float. /
              ('complex64,DT_COMPLEX64,NIFTI_TYPE_COMPLEX64'      ,8,32,None),  #/! 64 bit complex = 2 32 bit floats. /
              ('float64,double,DT_FLOAT64,NIFTI_TYPE_FLOAT64'    ,8,64,'float'),  #/! 64 bit float = double. /
              ('rgb,rgb24,DT_RGB24,NIFTI_TYPE_RGB24'     ,3,128,None) ,  #/! 3 8 bit bytes. /
              ('ushort,uint16,DT_UINT16,NIFTI_TYPE_UINT16'   ,2,512,'ushort') ,  #/ unsigned short (16 bits)     /
              ('uint32,DT_UINT32,NIFTI_TYPE_UINT32'        ,4,768,'uint') ,  #/ unsigned int (32 bits)   /
              ('int64,DT_INT64,NIFTI_TYPE_INT64'        ,8,1024,'int') ,  #/ long long (64 bits)      /
              ('uint64,DT_UINT64,NIFTI_TYPE_UINT64'           ,8,1280,'uint') ,  #/ unsigned long long (64 bits) /
              ('float128,longdouble,DT_FLOAT128,NIFTI_TYPE_FLOAT128'         ,16,1536,'float' ) ,  #/ long double (128 bits)   /
              ('complex128,DT_COMPLEX128,NIFTI_TYPE_COMPLEX128',16,1792,None) ,  #/ double pair (128 bits)   /
              ('complex256,DT_COMPLEX256,NIFTI_TYPE_COMPLEX256',32,2048,None),  #/ long double pair (256 bits)  /
              ('native,original,input', None, None,'input')  # / long double pair (256 bits)  /

              ]
    # ---------- find new type string in LUT
    if 'dtnum' in matchtype:
        aMatch=[ii for ii,xx in enumerate(aTypeLUT) if fNewTypeString== xx[2]]
    else:
        if 'contain' in matchtype: aMatch=[ii for ii,xx in enumerate(aTypeLUT) if fNewTypeString in xx[0]]
        else: aMatch=[ii for ii,xx in enumerate(aTypeLUT) if fNewTypeString in xx[0].split(',')]

    if len(aMatch)<1:
        logMsg(log,"no match for type string %s." %fNewTypeString,'warning')
        return None


    aNewType=aTypeLUT[aMatch[0]]

    return aNewType



# =============================================================
# =============================================================
def getNiftiDataTypeAsString(fNiftiImg,mapToSlicer=False):
    """returns datatype of NIFTI as string """
    if isinstance(fNiftiImg,str): aImg = Plib_fileIO.readNifti(fNiftiImg)
    else: aImg = fNiftiImg
    aBuf = NiftiDataType(aImg.header['datatype'],matchtype='dtnum')
    if mapToSlicer: aTypeStr = aBuf[-1]
    else: aTypeString = aBuf[0].split(',')[0]

    return aTypeString


# =============================================================
# =============================================================

def SegSimilarity(fSegImage, fRefImage, **keywords):
    """computes a collection of similarity metrics between two labelmaps, Dice etc.

    # fROIImgName: NIFTI object or filename
    # fLabelDict: dictionary with csv string, e.g. fLabelDict['thalamus']= '7,8,46,47'
    # target=fNiftiTarget: NIFTI object or filename of measure target, i.e. instead of ROI counts, the ROI mask is 
            applied to the target image and the corresponding target voxels are summed (binary or weighted)
    # returns dictionary with matching entries
    # https://en.wikipedia.org/wiki/Sensitivity_and_specificity

    # TP = true positives, i.e. voxel count of intersection img & ref
    # FP = false positives
    # TN = true negatives
    # TN2 = scaled true negatives = TN * scale
    #
    # a objectOverlapThreshold<1 is interpreted as fraction, indicating we evaluate overlap relative to object size. 
    objectOverlapThreshold>1 we interpret as absolute voxel count. E.g. objectOverlapThreshold=0.1 means a TPos 
    requires at least 10% overlap, whereas objectOverlapThreshold=30 means a TPos requires at least 30 voxels, 
    irrespective of object size.
    # 'ImgLabel' defines what labels are extracted from reference and target image. This can be a single label to 
    use/extract or 0 to mean (>0) all nonzero voxels
    """
   
    # Cython compiled fast Hausdorff: (https://github.com/mavillan/py-hausdorff)

    # zzHH from hausdorff import hausdorff

    fLog = None
    fVerbose = False
    fTarget = None
    fNormalize = 0  # fraction of max to normalize to 1, i.e. 1 means dividing by max. 0.8 means dividing by 0.8*max and clipping to 1
    fWeightedSum = False
    fImgLabel = [0]  # list of labels to evaluate, 0 indicates >0
    fRefImgLabel = [0]

    # ----------------------------- initialize result dict
    # initialize with legend only. If keyword 'usage' is set, only this legend is returned as a usage aid
    # result metrics are two separate calls to StdSimilarity, once for voxels and once for objects, plus Hausdorff metrics for both and histograms of object sizes.

    # labels for output label image showing object FPos/FNeg....
    aCombLegend = {'TPosObj_TP': 1, 'TPosObj_FP': 2, 'TPosObj_FN': 3, 'FPosObj': 4, 'FNegObj': 5, 'Spurious_FP': 6}

    # ----------------------------- keyword defaults
    aParamSet = {'log': None,  # logger object
                 'ROI': {},  # dict with ROI to evaluate
                 'RefLabel': [0],  # list of labels to evaluate, 0 indicates >0
                 'ImgLabel': [0],  # list of labels to evaluate, 0 indicates >0
                 'scaleTN': 1.0,  # scale factor for true negative reference
                 'TNegMask': None,  # mask image to use as reference for true negatives
                 'saveObjectImage': True,  # flag for returning connnectivity images (both ref & target)
                 'saveRawObjectImage': False,  # flag to save & return the raw labelmaps before splitting
                 'saveOverlapImage': True,
                 # flag for returning an overlap image showing TPos, FPos and fNeg voxels as separate labels
                 'imgXform': None,
                 # if set, the affine portion is used for the optimization but then discarded and only the rigid portion of thde Xform is applied.
                 'NAsymbol': 'NA',  # placeholder for "not-available metrics", set as dictionry default value
                 'objects': True,  # if False no connectivity analysis is performed
                 'minsize': 0,  # minimal size of objects to consider
                 'usage': False,  # if True only returns list of metrics
                 'objectSizeHistBin': [0, 10, 50, 200, 1000],  # bins for histogram of object sizes
                 'TNegRefObjSize': 3000,
                 # median object/lesion size in uLiter (will be divided by Voxel Volume), used as reference to determine True negative lesion count
                 'objectOverlapThreshold': 0.05,
                 # min. overlap to consider object a TPos. If <1 then relative size (%) is used
                 'objectOverlapHDFPosThreshold': 0.5,
                 # min. fraction overlap to include/merge ref object in FPos ObjectHausdorff
                 # passed on to MPlib_Image.Islands:
                 'splitObjects': False,  # flag to run split islands step (on islands > splitIslandIncludeSize)
                 'splitOpenKernelSize': 3,  # kernel for opening to separate islands
                 'splitOpenRepeats': 1,  # repeats for morph.opening to separate islands
                 'splitOpenKernel2D': 0,
                 # flag & axis direction for 2D-opening (1=original axis, 2=flip 0-1, 3 =flip 0-2
                 'splitIslandIncludeSize': 100,  # min. size threshold for islands to include in separation
                 'splitIslandIterationLimit': 100
                 # ,max.iteration limit for assigning boundary voxels. Should not be reachable.
                 }

    fVoxeDiffTolerance = 0.1
    # ----------------------------- overwrite keywords if provided
    if keywords:
        for xx in keywords: aParamSet[xx] = keywords[xx]

    # ----------------------------- initialize result dictionary
    # result dict contains fields from two calls to StdSimilarity, one per-voxel and one per object.
    # To distinguish the two classes we prepend the string 'Voxel' and 'Object' to all result fields.
    # An "empty" call to the routine returns an empty result dict
    aRes = StdSimilarity({}, keyPrefix='Object')
    aRes['Legend'] = StdSimilarity({}, keyPrefix='Object')
    aBuf = StdSimilarity({}, keyPrefix='Voxel')
    aRes.update(aBuf)
    aRes['Legend'].update(aBuf)

    # ---- target image header info
    aTargetData = fSegImage
    #aTargetImgHdr = fSegImage.header
    #aTargetData = np.asanyarray(fSegImage.dataobj)
    #aVoxelSize = np.array(aTargetImgHdr.get_zooms())
    #aVoxelVolume = np.prod(aVoxelSize)
    #aTargetImgVoxelCount = np.prod(fSegImage.shape)

    # ---- reference (gold standard) image data
    aRefData = fRefImage
    #aRefImgHdr = fRefImage.header
    #aRefData = np.asanyarray(fRefImage.dataobj)
    #aRefVoxelSize = np.array(aRefImgHdr.get_zooms())
    #aRefVoxelVolume = np.prod(aRefVoxelSize)
    #aRefVoxelCount = np.prod(fRefImage.shape)
    
    # ----------------------------- true negative mask
    # aTNegMaskImg: the mask image used to determine false negatives, i.e. a segmented object could occur anywhere
    # within this mask, i.e. any voxel within this mask is a potential TNeg:
    # provides as keyword parameter 'TNegMask'. If none is given we use the entire image block:
    if aParamSet['TNegMask']:
        aTNegMaskImg = aParamSet['TNegMask']
        if aTargetData.shape != aTNegMaskImg.shape: raise Exception(
            'shape mismatch true neg. mask image= %s, but target image=%s' % (
            str(aTNegMaskImg.shape), str(aTargetData.shape)))
    else:
        if aParamSet['log']: aParamSet['log'].logMsg(
                         "no True Negative Mask image provided, using full image block %s." % (str(aTargetData.shape)),
                         'info')
        aTNegMaskImg = np.ones(aTargetData.shape, dtype=np.uint8)

    

    #aRes['VoxelDim'] = '%.2f x %.2f x %.2f ' % (aRefVoxelSize[0], aRefVoxelSize[1], aRefVoxelSize[2])
    #aRes['Voxel2uL'] = np.prod(aRefVoxelSize)  # assuming voxel dimension unit is mm
  
    # ----- QC: verify that images have matching dimensions:
    if aTargetData.shape != aRefData.shape:
        if aParamSet['log']: aParamSet['log'].logMsg('shape mismatch ref image= %s, but target image=%s' % (str(aRefData.shape), str(aTargetData.shape)), 'error')
        return None


    # ----------------------------- image dimension voxel count
    aNN = np.prod(aRefData.shape)

    # ----------------------------- working image buffers
    # make a copy because we need to build a binary mask of specific labels
    #aTargetROI = np.zeros(aTargetData.shape, dtype=np.uint8)
    #aRefROI = np.zeros(aRefData.shape, dtype=np.uint8)
    aRefROI = buildROI(aRefData, aParamSet['ROI']['label'], filter=None)
    aTargetROI = buildROI(aTargetData, aParamSet['ROI']['label'], filter=None)


    # ---- setup result dictionary
    # the standard similarity routine expects a dictionary with TPos, FPos etc. counts.  That dictionary is copied as part of the final result dict. We setup aBufCount as initial dict passed to StdSimilarity()
    aBufCount = {}

    # total count of nonzero pixels in the two images (img , ref)
    aBufCount['CountTarget'] = float(np.count_nonzero(aTargetROI))
    aBufCount['CountRef'] = float(np.count_nonzero(aRefROI))
    if aParamSet['log']: aParamSet['log'].logMsg(
                     "total image,reference voxels: %i , %i." % (aBufCount['CountTarget'], aBufCount['CountRef']),
                     'info')
    # conversion factor voxels -> ml
    # empirical True Negative scaling factor: all TNeg metrics will be scaled by this factor to increase dynamic range. For better comparison it is recommended to use this to scale the TNeg down to about the same order of magnitute as the other counts (TPos, FPos, FNeg)
    aBufCount['scaleTN'] = float(aParamSet['scaleTN'])

    # ------------- VOXEL-BASED evaluation
    aBufCount['TPos'] = float(np.count_nonzero(np.logical_and(aRefROI, aTargetROI)))  # TP
    # true negatives: TNegMask & (! img & !ref) :
    # aTNegJointImg is the basis for both the voxel-wise and object-wise TNeg estimate.
    aTNegJointImg = np.logical_and(aTNegMaskImg,
                                   np.logical_and(np.logical_not(aRefROI), np.logical_not(aTargetROI)))

    aBufCount['TNeg'] = float(np.count_nonzero(aTNegJointImg))  # TN
    aBufCount['FPos'] = float(np.count_nonzero(np.logical_and(np.logical_not(aRefROI), aTargetROI)))  # FP
    aBufCount['FNeg'] = aBufCount['CountRef'] - aBufCount['TPos']

    if aParamSet['log']: aParamSet['log'].logMsg(
                     "total voxel count (image,ref) = %i ,%i" % (aBufCount['CountTarget'], aBufCount['CountRef']),
                     'info')

    # aRes will contain a copy of aBufCount
    aResVoxel = StdSimilarity(aBufCount, log=aParamSet['log'], keyPrefix='Voxel')
    if aParamSet['log']: aParamSet['log'].logMsg( "global stats: FPos = %i , Sensitivity(TPR)=%.2f, Dice=%.2f " % (
    aResVoxel['VoxelFPos'], aResVoxel['VoxelTPR'], aResVoxel['VoxelDice']), 'info')
    aRes.update(aResVoxel)

    #  voxel-based Hausdorff:
    """
    if aParamSet['voxelHausdorff']:
        if aParamSet['log']: aParamSet['log'].logMsg( "computing voxel-based Hausdorff...", 'info')
        aRes['VoxelHausdorff'] = Hausdorff(aTargetROI, aRefROI)
    else:
        aRes['VoxelHausdorff'] = aParamSet['NAsymbol']
    # if object-based analysis is not requested, we are done here:
    if not aParamSet['objects']:
        if aParamSet['log']: aParamSet['log'].logMsg( "no object-based metrics requested. Returning.", 'info')
        return aRes
    """

    # ------------- OBJECT-BASED evaluation

    # this runs a connectivity filter to estimate objects and then determine "similarity" metrics per-object.
    # connectivity is run 3x:
    #  1) over the UNION of target & reference (aIslandsUnion):  for  Detection & Outline Error based on Wack et al.
    #  2) over the reference image (aIslandsRef): needed to determine TPos & FNeg objects
    #  3) over the target image (aIslandsTarget): needed to determine FPos objects
    # the resulting objects are then each evaluated individually and classified as TPos, FPos etc. We then repeat the
    # standard metrics for the object counts
    # object-criteria: to decide if an object is a TPos, FPos or FNeg we measure the overlap and set a min. threshold
    #                  for a TPos, i.e. if the overlap is > threshold, then we count the object as a TPos.
    # TPos:  any reference object with overlap > x
    # FNeg:  any reference object with overlap < x
    # FPos:  any target object with overlap < x
    # TNeg:  estimate : (!ref & !img ) / mean_object_size
    #        TNeg objects we estimate by dividing the negative pixelspace by a reference lesion size/area.
    #        This seeks to estimates how many "non-lesions" would fit into the residual area.
    #        Rather than just an arithmetic approach, a bit more geometry It might make sense to erode the area first
    #        to eliminate small sparse regions which could not hold another lesion.
    #  true negative lesion count:
    # we have the same issue here as for voxels, in that TNeg is hampered by a reasonable definition of what in this
    # case constitues a "measurement". Unlike a diagnostic test which delivers a single results, a segmentation
    # provides millions of voxels that are not feasible as a reference. To get usable numbers we need TNeg in the
    # same order of magnitude as TP. For the global voxel metric we can use ICV or WM (or fractions thereof), but
    # for object counts we have no objects to draw from. Here we could use TN = NAWM / LV0, where NAWM is the normal
    # WM (i.e. GS WM mask * inverted lesion mask) and LV= is a standard reference lesion size, e.g. provided as
    # parameter and derived from a gold-standard or training/study set. That would yield the max. number of
    # lesions (of average size LV0) that would fit within the NAWM.

    # Detection & Outline Error
    # Wack et al. BMC Medical Imaging 2012, 12:17
    # this metric is object-based, but evaluates connectivity on the UNION of both images. Each region in the union
    # is classified as CR1,CR2 or CR12 based on whether it contains ONLY labels of rater1 (CR1), or ONLY labels of
    # rater2 (CR2) or ANY label of both (CR12)
    # outside the context of the union object region, CR1 and CR2 would be false pos & false neg., respectively.
    # In other words, if any union region contains BOTH fPos AND fNeg, it is classified as CR12. This enables to
    # distinguish cases where the raters agree in the detection, but disagree on how it should be outlined.
    # note that we use the UNION to define connectivity objects ONLY for the use of the "Detection & Outline Error".
    # For the plain object-based sensitivity (FPos etc. in terms of detection, we use the normal reference and target
    # images to define objects.

    # -------------- Objects of UNION (img or ref)
    if aParamSet['log']: aParamSet['log'].logMsg( "processing islands for Union image...", 'info')
    aIslandsUnion = Islands(np.logical_or(aRefROI, aTargetROI), log=aParamSet['log'],  connectivity=2, minsize=aParamSet['minsize'], saveRawObjectImage=False)
    if aParamSet['log']: aParamSet['log'].logMsg(
                     "objects union (min size=%i):  %i" % (aParamSet['minsize'], aIslandsUnion['objnum']), 'info')
    # -------------- Objects of ref
    # note all the parameters re. object separation (morph. filter sizes etc) are passed along in **aParamSet:
    if aParamSet['log']: aParamSet['log'].logMsg( "processing islands for reference image...", 'info')
    aIslandsRef = Islands(aRefROI, connectivity=2, **aParamSet)
    if aParamSet['log']: aParamSet['log'].logMsg(
                     "reference objects (min size=%i):  %i" % (aParamSet['minsize'], aIslandsRef['objnum']), 'info')

    # -------------- Objects of target
    # note all the parameters re. object separation (morph. filter sizes etc) are passed along in **aParamSet:
    if aParamSet['log']: aParamSet['log'].logMsg( "processing islands for target image...", 'info')
    aIslandsTarget = Islands(aTargetROI, connectivity=2, **aParamSet)
    if aParamSet['log']: aParamSet['log'].logMsg(
                     "target objects (min size=%i):  %i" % (aParamSet['minsize'], aIslandsTarget['objnum']), 'info')

    # -------------- Object list UNION
    # for each union CR we count the voxels also in img and refimg. The tuple contains:
    # (label, union size, count img, count refimg). Thus any tuple (xx,xx, 0, xx) = False Neg = CR2, (xx,xx, xx, 0) = False Pos = CR2 and those with no zeros are CR12
    aObjectUnionList = [[ii + 1, xx, np.count_nonzero(np.logical_and((aIslandsUnion['img'] == ii + 1), aTargetROI)),
                         np.count_nonzero(np.logical_and((aIslandsUnion['img'] == ii + 1), aRefROI)), 0] for ii, xx in
                        enumerate(aIslandsUnion['objsizes'])]
    # add overlap area. Note that for zero overlap, either xx[2] or xx[3] will be 0 and the other will be the same as xx[1] and hence xx[4]=0
    for ii, xx in enumerate(aObjectUnionList): xx[4] = xx[2] + xx[3] - xx[1]
    aUnionFPos = [xx[2] for xx in aObjectUnionList if xx[3] == 0]
    aUnionFNeg = [xx[3] for xx in aObjectUnionList if xx[2] == 0]
    aUnionTPos = [xx[1] - xx[4] for xx in aObjectUnionList if xx[4] > 0]
    # Detection Error = sum of objects sizes with NO overlap
    aRes['ObjectDetectionError'] = sum(aUnionFPos) + sum(aUnionFNeg)
    # Outline Error = for objects with SOME overlap: sum of pixels marked by only 1 rater, i.e Fpos + FNeg
    aRes['ObjectOutlineError'] = sum(aUnionTPos)
    aRes['ObjectUnionMTA'] = 0.5 * aRes['VoxelCountTarget'] + aRes[
        'VoxelCountRef']  # mean total area, used as normalizer. The sizes for ref and target were already calculated above
    # note that these counts will differ form the ones below where the union connectivity deviates:
    aRes['ObjectUnionTPos'] = len(aUnionTPos)  # True pos. counts
    aRes['ObjectUnionFPos'] = len(aUnionFPos)  # False pos. counts
    aRes['ObjectUnionFNeg'] = len(aUnionFNeg)  # false neg. counts

    # -------------- Object list REFERENCE
    # object lists for ref and target have a column less, since the overlap with itself is always 100%.
    # So we have [ label, size, overlap, % overlap] :
    # %overlap is calculated below as xx[2]/xx[1] and is NOT the same as dice, since we're not comparing two objects here,
    # but just the detection & coverage of 1 object
    aRes['ObjectRefList'] = [
        [ii + 1, xx, np.count_nonzero(np.logical_and((aIslandsRef['img'] == ii + 1), aTargetROI)), 0] for ii, xx in
        enumerate(aIslandsRef['objsizes'])]
    # we add overlap in % (fraction) for reference and target
    for xx in aRes['ObjectRefList']: xx[3] = float(xx[2]) / xx[1]

    # -------------- Object list TARGET
    aRes['ObjectTargetList'] = [
        [ii + 1, xx, np.count_nonzero(np.logical_and((aIslandsTarget['img'] == ii + 1), aRefROI)), 0] for ii, xx in
        enumerate(aIslandsTarget['objsizes'])]
    # we add overlap in % (fraction) for reference and target
    for xx in aRes['ObjectTargetList']: xx[3] = float(xx[2]) / xx[1]

    # a objectOverlapThreshold<1 is interpreted as fraction, indicating we evaluate overlap relative to object size. objectOverlapThreshold>1 we interpret as absolute voxel count. E.g. objectOverlapThreshold=0.1 means a TPos requires at least 10% overlap, whereas objectOverlapThreshold=30 means a TPos requires at least 30 voxels, irrespective of object size.
    if aParamSet['objectOverlapThreshold'] > 1:
        aIndexForOverlap = 2
    else:
        aIndexForOverlap = 3
    aThresholdStr = ['absolute voxel count', '% object size']
    if aParamSet['log']: aParamSet['log'].logMsg( "using a threshold of %f (%s) as min. to decide object overlap." % (
    float(aParamSet['objectOverlapThreshold']), aThresholdStr[aIndexForOverlap - 2]), 'info')

    aRefObjOverlap = np.array([xx[aIndexForOverlap] for xx in aRes['ObjectRefList']])
    aTargetObjOverlap = np.array([xx[aIndexForOverlap] for xx in aRes['ObjectTargetList']])

    # build input dict for StdSimilarity: note the 'Object' prefix is prepended by the StdSimilarity, so the input key remain:
    aBuf2 = {}
    aBuf2['TPos'] = np.count_nonzero(aRefObjOverlap >= aParamSet['objectOverlapThreshold'])
    aBuf2['FNeg'] = np.count_nonzero(aRefObjOverlap < aParamSet['objectOverlapThreshold'])
    aBuf2['FPos'] = np.count_nonzero(aTargetObjOverlap < aParamSet['objectOverlapThreshold'])

    # TNeg estimate (see above): (!ref & !img ) / mean_object_size
    # aTNegJointImg (calculated above) is the voxel mask of all negative image voxels. We divide this by a reference object size to get a TNeg count estimate
    aBuf2['TNeg'] = aRes['VoxelTNeg'] / aParamSet['TNegRefObjSize']
    # NOTE: the scale factor scaleTN will be applied IN ADDITION to the TNegRefObjSize. TNegRefObjSize serves only to convert from voxel counts to object counts. The global correction  scaleTN still applies:
    aBuf2['scaleTN'] = aRes['VoxelscaleTN']

    # ------- run standard performance metrics on object counts
    aResObj = StdSimilarity(aBuf2, log=aParamSet['log'], keyPrefix='Object')
    aResObj['ObjectOverlapThreshold'] = aParamSet['objectOverlapThreshold']
    if aParamSet['log']: aParamSet['log'].logMsg( "object stats: %i objects, %i FPos, %i FNeg, dice=%.2f" % (
    aResObj['ObjectGSPos'], aResObj['ObjectFPos'], aResObj['ObjectFNeg'], aResObj['ObjectDice']), 'info')
    # ---- consolidate:
    # merge results of the Voxel- and Object-based calls:
    aRes.update(aResObj)

    # ----------------------------- object sizes and overlap for Reference (GS) objects
    # builds tuple list with: (index, obj.size in voxels, overlap count)
    aRes['ObjectList'] = [(ii + 1, xx, np.count_nonzero(np.logical_and((aIslandsRef['img'] == ii + 1), aTargetROI)))
                          for ii, xx in enumerate(aIslandsRef['objsizes'])]
    aRes['ObjectTPR'] = float(sum([xx[2] > 0 for xx in aRes['ObjectList']])) / float(
        len(aRes['ObjectList']))  # TPR = TP_objects / N_objects
    aTPRbuf = [float(xx[2]) / xx[1] for xx in aRes['ObjectList']]

    aRes['ObjectTPR.mean'] = np.mean(aTPRbuf)
    aRes['ObjectTPR.std'] = np.std(aTPRbuf)
    # --------- object sizes & size histogram
    aHistBins = sorted(aParamSet['objectSizeHistBin'])
    aMaxSize = np.max(np.concatenate((aIslandsTarget['objsizes'], aIslandsRef['objsizes'])))
    if np.max(aHistBins) < aMaxSize: aHistBins.append(
        aMaxSize)  # if histogram bin range does not cover the range, we add max. to ensure all values are included
    aRes['ObjectSizeHistRef'] = np.histogram(aIslandsRef['objsizes'], aHistBins)[0]
    aRes['ObjectSizeHistTarget'] = np.histogram(aIslandsTarget['objsizes'], aHistBins)[0]
    aRes['ObjectSizeHistBin'] = aHistBins
    aRes['ObjectSize.min'] = np.min(aIslandsRef['objsizes'])
    aRes['ObjectSize.max'] = np.max(aIslandsRef['objsizes'])
    aRes['ObjectSize.mean'] = np.mean(aIslandsRef['objsizes'])
    aRes['ObjectSize.std'] = np.std(aIslandsRef['objsizes'])
    aRes['ObjectSize.median'] = np.median(aIslandsRef['objsizes'])

    if aParamSet['log']: aParamSet['log'].logMsg( "object size histogram (ref): %s" % (str(aRes['ObjectSizeHistRef'])), 'info')
    if aParamSet['log']: aParamSet['log'].logMsg( "object size histogram (target): %s" % (str(aRes['ObjectSizeHistTarget'])),
                     'info')
    if aParamSet['log']: aParamSet['log'].logMsg( "object size histogram (bins): %s" % (str(aRes['ObjectSizeHistBin'])), 'info')
    """
    if aParamSet['objectHausdorff']:
        # ----- per object Hausdorff
        # for the ObjectHausdorff we evaluate 2 sets of corresponding objects: 1) TruePos vs. False Neg. voxels for all true pos objects (ref.lesions with min.overlap), 2) FalsePos voxels of TPos objects vs. reference objects. While 1) is obvious (the two sets are subsets of a reference object), the case for 2) requires a correspondence between a Target object and a reference object. We define that as the reference object with the most overlapping voxels (as one target object may overlap with multiple ref. objects)
        # hence there will be 2 object-based Hausdorff metrics:
        # aRes['ObjectHausdorff_FPos']: HD for false-positive around a true-pos object
        # aRes['ObjectHausdorff_FNeg']: HD for false-negative voxels within a true-pos object
        # note that the image-based HD would be too slow for the object-based evaluation.
        #  re. Hausdorff: it makes little sense to calculate HD for false pos. or false neg OBJECTS, since the distances to the next object are arbitrary and meaningless. So we can limit the search to TPosObj_TP' and 'TPosObj_FP', since for those we can assume a reasonable correspondence (the overlapping object). One should be aware though, that the "ObjectHausdorff" does therefore NOT include/evaluate all voxels, i.e. FPos Objects and fNeg Objects are ignored.

        # TPos object voxels
        aHDImg1 = aIslandsRef['img'] * aTargetROI
        aHDSet1 = np.unique(aHDImg1)[1:]  # list of ref.labels that are TPos, index 0 is background
        # aHDList1=[ Hausdorff(np.logical_and(aIslandsRef['img']==xx,aTargetROI), np.logical_and(aIslandsRef['img']==xx,np.logical_not(aTargetROI))) for xx in aHDSet1]
        # note that HD==0 is possible, if the target object completely envelops the reference object, in which case bi2 is empty.  As this is not a feasible result, we opt to skip such cases
        # aHDRes=[None]*len(aHDSet1)
        if aParamSet['log']: aParamSet['log'].logMsg( "calculating Object Hausdorff (FNeg) for %i objects..." % (len(aHDSet1)),
                         'info')
        aHDRes = []
        for ii, xx in enumerate(aHDSet1):
            ai = np.where(np.logical_and(aIslandsRef['img'] == xx, aTargetROI))
            bi = np.where(np.logical_and(aIslandsRef['img'] == xx, np.logical_not(aTargetROI)))
            ai2 = np.ascontiguousarray(np.transpose(np.array(ai)), dtype=np.float64)
            bi2 = np.ascontiguousarray(np.transpose(np.array(bi)), dtype=np.float64)
            # skip empty sets:
            if len(ai2) < 1 or len(bi2) < 1: continue
            try:
                aHD = Hausdorff(ai2, bi2)
            except Exception as aErr:
                if aParamSet['log']: aParamSet['log'].logMsg( "Hausdorff distance calc failed: %s" % (str(aErr)), 'warning')
                aHD = -1

            aHDRes.append(aHD)

        if aHDRes:
            aRes['ObjectHausdorff_FNeg_min'] = np.min(aHDRes)
            aRes['ObjectHausdorff_FNeg_max'] = np.max(aHDRes)
            aRes['ObjectHausdorff_FNeg_mean'] = np.mean(aHDRes)
            aRes['ObjectHausdorff_FNeg_median'] = np.median(aHDRes)
            aRes['ObjectHausdorff_FNeg_std'] = np.std(aHDRes)
            if aParamSet['log']: aParamSet['log'].logMsg( "%i of %i objects ignored (%.1f%%) for ObjectHausdorff_FNeg" % (
            len(aHDSet1) - len(aHDRes), len(aHDSet1), 100. * (1.0 - float(len(aHDRes)) / len(aHDSet1))), 'info')

        else:
            aRes['ObjectHausdorff_FNeg'] = aParamSet['NAsymbol']
            if aParamSet['log']: aParamSet['log'].logMsg( "no valid objects found for ObjectHausdorff_FNeg", 'warning')

            # scipy.spatial.distance.directed_hausdorff(ai2, bi2) requires scipy 0.19 which is not avail. as binary for macOSSierra

        # fPos set is derived from TargetIslands
        aHDImg2 = aIslandsTarget['img'] * aRefROI
        aHDSet2 = np.unique(aHDImg2)[1:]  # list of TARGET object labels that are TPos, index 0 is background
        aHDRes2 = []
        if aParamSet['log']: aParamSet['log'].logMsg( "calculating Object Hausdorff (FPos) for %i objects..." % (len(aHDSet2)),
                         'info')
        for ii, xx in enumerate(aHDSet2):
            aiTP = np.where(np.logical_and(aIslandsTarget['img'] == xx, aRefROI))

            aRefLbl = aIslandsRef['img'][aiTP[0], aiTP[1], aiTP[2]]
            # note that the aIslandsRef['objsizes'] array starts with object 1, i.e. object 1 is index 0.
            aUniqueRefLbl = np.unique(aRefLbl)

            aRefXXOverlap = [np.count_nonzero(aRefLbl == kk) for kk in aUniqueRefLbl] / aIslandsRef['objsizes'][
                aUniqueRefLbl - 1]
            # we include ALL lesions that have more than x% overlap, i.e. for the purpose of HD measure we build a pseudo lesion that is the union of all ref lesions.
            aRes['ObjectHausdorffFPosThreshold'] = aParamSet['objectOverlapHDFPosThreshold']
            if len(aUniqueRefLbl) > 1:
                aiFPref = aUniqueRefLbl[np.argwhere(aRefXXOverlap > aParamSet['objectOverlapHDFPosThreshold'])]
            else:
                aiFPref = aUniqueRefLbl
            # build a FPos buffer image, which is the target object (label xx) with all the reference objects punched out
            aBuf = np.copy(aIslandsTarget['img'] == xx)
            for yy in aiFPref: aBuf[aIslandsRef['img'] == yy] = 0
            aiFP = np.where(aBuf > 0)
            # we compare FPos voxels with the whole reference object(s)
            aBuf = np.zeros(aRefROI.shape)
            for yy in aiFPref: aBuf[aIslandsRef['img'] == yy] = 1
            aiTP = np.where(aBuf > 0)

            ai2 = np.ascontiguousarray(np.transpose(np.array(aiTP)), dtype=np.float64)
            bi2 = np.ascontiguousarray(np.transpose(np.array(aiFP)), dtype=np.float64)
            # skip empty sets: this occurs when the target object is completely within the reference object. IN that caase we have no FPos, but only FNeg. The corresponding HD between TPos and FNeg is computed above, i.e. this case/object is covered and skipping is the proper thing to do here.
            if len(ai2) < 1 or len(bi2) < 1: continue

            try:
                aHD2 = Hausdorff(ai2, bi2)
            except Exception as aErr:
                if aParamSet['log']: aParamSet['log'].logMsg( "Hausdorff distance calc failed: %s" % (str(aErr)), 'warning')
                aHD2 = -1

            aHDRes2.append(aHD2)

        if aHDRes2:
            aRes['ObjectHausdorff_FPos_min'] = np.min(aHDRes2)
            aRes['ObjectHausdorff_FPos_max'] = np.max(aHDRes2)
            aRes['ObjectHausdorff_FPos_mean'] = np.mean(aHDRes2)
            aRes['ObjectHausdorff_FPos_median'] = np.median(aHDRes2)
            aRes['ObjectHausdorff_FPos_std'] = np.std(aHDRes2)
            if aParamSet['log']: aParamSet['log'].logMsg( "%i of %i objects ignored (%.1f%%) for ObjectHausdorff_FPos" % (
            len(aHDSet2) - len(aHDRes2), len(aHDSet1), 100. * (1.0 - float(len(aHDRes2)) / len(aHDSet2))), 'info')
        else:
            if aParamSet['log']: aParamSet['log'].logMsg( "no valid objects found for ObjectHausdorff_FPos", 'warning')
            aRes['ObjectHausdorff_FPos'] = aParamSet['NAsymbol']
        # ------ combined HD statistics for FPos + FNeg voxels
        aHDBuf = aHDRes + aHDRes2
        if aHDBuf:
            aRes['ObjectHausdorff_All_min'] = np.min(aHDBuf)
            aRes['ObjectHausdorff_All_max'] = np.max(aHDBuf)
            aRes['ObjectHausdorff_All_mean'] = np.mean(aHDBuf)
            aRes['ObjectHausdorff_All_median'] = np.median(aHDBuf)
            aRes['ObjectHausdorff_All_std'] = np.std(aHDBuf)
        else:
            if aParamSet['log']: aParamSet['log'].logMsg( "no valid objects found for ObjectHausdorff_All", 'warning')
            aRes['ObjectHausdorff_All'] = aParamSet['NAsymbol']
    """
    # ----------------------------- build overlap labelmaps
    # we build a combination image
    # to show both voxel- and object analysis in one labelmap.
    # we distinguish objects that are TPos, FPos and FNeg
    # within a TPos object we distinguish FPos anf FNeg pixels
    # labels are defined by aCombLegend (defined at outset, but not exposed)
    #   ----- TPos objects:
    # TPos voxels of a TPos obj = 1  (green)
    # FPos voxels of a TPos obj = 2 (darker red, magenta)
    # FNeg voxels of a TPos obj = 3 (darker yellow e.g. 220 200 0 )
    #   ----- FPos objects:
    # all voxels of a FPos obj = 4  (yellow)
    #   ----- FNeg objects:
    # all voxels of a FNeg obj = 5  (red)

    # aCombLegend={'TPosObj_TP': 5 , 'TPosObj_FP': 4 , 'TPosObj_FN': 3 ,'FPosObj': 2 , 'FNegObj': 1}
    if aParamSet['saveOverlapImage']:
        # indices/labels of True Pos. objects:
        aTPosObjectIndices = 1 + np.argwhere(aRefObjOverlap >= aParamSet['objectOverlapThreshold'])
        aFNegObjectIndices = 1 + np.argwhere(aRefObjOverlap < aParamSet['objectOverlapThreshold'])
        # note this refers to target image:
        aFPosObjectIndices = 1 + np.argwhere(aTargetObjOverlap < aParamSet['objectOverlapThreshold'])

        # we start with label 2 (TPosObj_FP) as image, then add the other labels:
        # since labels 1,3,4,5 are explicitly overwritten below, all that would be left is label 2. This has 1 exception though, which are small objects below the island size filter that never make it to objects. Those would not be label 2 but label 4 (FPos). One could argue either way if those single voxels should be included at all. We leave them with the understanding that the overlap image is intended for debugging and tuning etc. We also label them with a separate label: 6 = false positive spurious voxels. Those are voxels NOT present in the TargetObject image

        aRes['OverlapMap'] = aCombLegend['TPosObj_FP'] * aTargetROI  # 2
        for xx in aFPosObjectIndices: aRes['OverlapMap'][aIslandsTarget['img'] == xx] = aCombLegend['FPosObj']  # 4
        for xx in aFNegObjectIndices: aRes['OverlapMap'][aIslandsRef['img'] == xx] = aCombLegend['FNegObj']  # 5
        for xx in aTPosObjectIndices:
            aRes['OverlapMap'][np.logical_and(aIslandsRef['img'] == xx, aTargetROI == 0)] = aCombLegend[
                'TPosObj_FN']  # 3
            aRes['OverlapMap'][np.logical_and(aIslandsRef['img'] == xx, aTargetROI > 0)] = aCombLegend[
                'TPosObj_TP']  # 1
        aRes['OverlapMap'][np.logical_and(aRes['OverlapMap'] == aCombLegend['TPosObj_FP'],
                                          np.logical_not(aIslandsTarget['img']))] = aCombLegend['Spurious_FP']
    else:
        aRes['OverlapMap'] = None
    aReturnImages = ['ObjectMapReference', 'ObjectMapReferenceRaw', 'ObjectMapTarget', 'ObjectMapTargetRaw']
    for xx in aReturnImages: aRes[xx] = None  # inintialize to avoid key error
    if aParamSet['saveObjectImage']:
        aRes['ObjectMapReference'] = aIslandsRef['img']
        aRes['ObjectMapReferenceRaw'] = aIslandsRef['lblraw']
        aRes['ObjectMapTarget'] = aIslandsTarget['img']
        aRes['ObjectMapTargetRaw'] = aIslandsTarget['lblraw']

    return aRes


# =============================================================
# =============================================================
def StdSimilarity(fCountDict, **keywords):
    """ calculates std. similarity,specificity etc. metrics
    # fCountDict input = dict with: 'FPos','FNeg','TPos','TNeg','scaleTN'
    # for definitions see https://en.wikipedia.org/wiki/Sensitivity_and_specificity
    #
    # returns:
    # aids: P = total objects present
    # P = TP+FN =  ref.count = number of reference objects present
    # N = reference for true negatives = count of non-occurrence. (see discussion on choice of N)
    # TPR = TP / P : true positive rate = % correctly identified / hit rate / recall
    # TNR = TN / N : true negative rate = % correctly NOT identified (see discussion on choice of N)

    keywords:
        log: None,  # logger object
        verbose: False, # verbose flag
        usage: False, # flag to return empty dict as legend only
        keyPrefix: '' # string to prepend all keys



        Result metrics (call function with usage=True will return this list:)
        'FPos': 'false positive count' ,
        'FNeg': 'false negative count' ,
        'TPos':'true positive count' ,
        'TNeg':'true negative estimate' ,
        'scaleTN':'scale for true negative estimate' ,
        'GSPos':'gold-standard positives total(gold-standard volume) (TPos+FNeg)' ,
        '_VolGS':'gold-standard volume = VoxelGSPos (TPos+FNeg)' ,
        '_VolTarget':'target volume = VoxelTFPos (TPos+FPos)',
        'GSNeg':'gold-standard negatives total(FPos+TNeg)' ,
        'GSANeg':'gold-standard adjusted negatives total (GSNeg*scaleTN)' ,
        'TFPos': 'all samples tested/declared as positive (target volume)(TPos+FPos)',
        'TFNeg':'all samples that tested/declared as negative (TNeg+FNeg)' ,
        'TFNeg':'all samples that are negative (TNeg+FNeg)' ,
        'TPR':'true positive rate (sensitivity) (TPos/GSPos)' ,
        'TNR':'true negative rate (specificity) (TNegSc/GSANeg)' ,
        'FPR':'false positive rate (fall-out) (FPos/GSANeg)' ,
        'FNR':'false negative rate (miss rate) (FNeg/GSPos)' ,
        'PPV':'positive predictive value (TPos/TFPos)' ,
        'NPV':'negative predictive value (TNegSc/TFNeg)' ,
        'FDR':'false discovery rate (1-PPV)' ,
        'FOR':'false omission rate (1-NPV)' ,
        'Accuracy':'accuracy (TPos+TNegSc)/(GSPos+GSANeg)',
        'F1':'F1-statistic (2*TPos/2*TFPos+FNeg)' ,
        'Dice':'Dice similarity index 2*TPos/(GSPos+FPos+TPos) ' ,
        'Jaccard':'Jaccard overlap index 1-(FPos+FNeg)/(TFPos+FNeg)' }


    """

    # ----- N : True Negative Reference
    # we distinguish in the use of the metrics computed here to explain the choice of N: the typical use of "specificity", true negative and related metrics is in a clinical test that is applied and yields one of two results: positive or negative. If testing the performance of a test in a sample cohort, we have a well defined count of positive and negative occurrences in that cohort, e.g. 30 Patients with disease X, 20 healthy controls. Hence P=30, N=20. So true negatives can be quantified precisely. 50 tests are performed, each test has a result. For image segmentation this is, or at least feels, different: only the positive results are explicitly recorded, the negative ones are implied. A negative in the segmentation context is a non-identified object or a non-segmented voxel. It's not a negative-measurement, if that particular region was looked at and rejected, but a non-measurment if the region was never actually considered. No explicit result is recorded, i.e. there is no explicit record that states: voxel/region X was inspected and no object/lesion was found there. Thus we have an issue on quantifiying and defining a thing that did NOT happen.  Here we need to distinguish the use of the metric: if we use specificity to objectively measure the performance of a system, then we can try to define N by a theoretical estimate. E.g for lesion segmentation we use the number of all WM voxels or the smallest possible region that could contain an independent lesion. This number will be orders of magnitude above the corresponding P. So we end up with P of o(2) and N of o(6), i.e. positives in the hundreds and negatives in the millions, leading to specificity~1. That is not incorrect, as the "true negative performance" of a visual inspection is typically very high: we may miss something that is there much more likely than we "hallucinate" and see objects that are not there. But our use of the metrics is different here in that we seek to compare different methods. Hence we want o(P) ~ o(N), i.e. we want the negative count to be on the same order as the positive one to get a good dynamic range in the metric.  Hence something like N=max(P) observed in equivalent settings would be a good estimate. To get a Nimage reference we introduce a scaling factor that brings N down to the same order.  So if we use WM as reference for lesion segmentation we need a scale of 0.1 or less.

    aRequiredInput = ('FPos', 'FNeg', 'TPos', 'TNeg', 'scaleTN')

    # --- the result metrics:
    # to get this summary, call with either an empty fCountDict or with a usage=True keyword
    # note that for segmentations, the object volumes are GSPos = gold-standard volume and TFPos = target volume
    aRes = {
        'FPos': 'false positive count',
        'FNeg': 'false negative count',
        'TPos': 'true positive count',
        'TNeg': 'true negative estimate',
        'scaleTN': 'scale for true negative estimate',
        'GSPos': 'gold-standard positives total(gold-standard volume) (TPos+FNeg)',
        '_VolGS': 'gold-standard volume = VoxelGSPos (TPos+FNeg)',
        '_VolTarget': 'target volume = VoxelTFPos (TPos+FPos)',
        'GSNeg': 'gold-standard negatives total(FPos+TNeg)',
        'GSANeg': 'gold-standard adjusted negatives total (GSNeg*scaleTN)',
        'TFPos': 'all samples tested/declared as positive (target volume)(TPos+FPos)',
        'TFNeg': 'all samples that tested/declared as negative (TNeg+FNeg)',
        'TFNeg': 'all samples that are negative (TNeg+FNeg)',
        'TPR': 'true positive rate (sensitivity) (TPos/GSPos)',
        'TNR': 'true negative rate (specificity) (TNegSc/GSANeg)',
        'FPR': 'false positive rate (fall-out) (FPos/GSANeg)',
        'FNR': 'false negative rate (miss rate) (FNeg/GSPos)',
        'PPV': 'positive predictive value (TPos/TFPos)',
        'NPV': 'negative predictive value (TNegSc/TFNeg)',
        'FDR': 'false discovery rate (1-PPV)',
        'FOR': 'false omission rate (1-NPV)',
        'Accuracy': 'accuracy (TPos+TNegSc)/(GSPos+GSANeg)',
        'F1': 'F1-statistic (2*TPos/2*TFPos+FNeg)',
        'Dice': 'Dice similarity index 2*TPos/(GSPos+FPos+TPos) ',
        'Jaccard': 'Jaccard overlap index 1-(FPos+FNeg)/(TFPos+FNeg)'}

    # ----------------------------- keyword defaults
    aParamSet = {'log': None,  # logger object
                 'verbose': False,  # verbose flag
                 'usage': False,  # flag to return empty dict as legend only
                 'keyPrefix': ''  # string to prepend all keys
                 }
    # ----------------------------- overwrite keywords if provided
    if keywords:
        for xx in keywords: aParamSet[xx] = keywords[xx]

    # ----------------------------- return usage only:
    # if calling with an empty dict or with keyword usage=True, we return the above aRes dict with the fields
    if fCountDict and not aParamSet['usage']:

        aMissing = [xx not in fCountDict for xx in aRequiredInput]
        if any(aMissing): raise Exception(
            'StdSimilarity: Missing input for %s' % (aRequiredInput[aMissing.index(True)]))

        # result dict will include the inputs:
        aRes = copy.deepcopy(fCountDict)
        for xx in aRes: aRes[xx] = float(aRes[xx])  # type cast to float
        aRes['GSPos'] = aRes['TPos'] + aRes['FNeg']  # total positives in the sample
        aRes['GSNeg'] = aRes['FPos'] + aRes['TNeg']  # total negatives in the sample
        aRes['TFPos'] = aRes['TPos'] + aRes['FPos']  # all samples made that are positive
        # scaleTN: we scale BOTH the TNeg metric and the GSNeg metric,with scaleTN to make the adjustment explicit
        aRes['GSANeg'] = aRes['scaleTN'] * aRes['GSNeg']
        aRes['TNegSc'] = aRes['scaleTN'] * aRes['TNeg']
        aRes['TFNeg'] = aRes['TNegSc'] + aRes['FNeg']  # all samples made that are negative

        # avoid division by zero below by catching degenerate input:
        if not all([aRes['GSPos'], aRes['GSNeg'], aRes['TFPos'], aRes['TFNeg']]):
            if aParamSet['log']: aParamSet['log'].logMsg("Invalid/degenerate input. Zero measurement? Check input dict.",
                             'warning')
            # force those to be in aRes to avoid key errors:
            aSet = ['TPR', 'TNR', 'FPR', 'FNR', 'FDR', 'PPV', 'NPV', 'FDR', 'FOR', 'Accuracy', 'F1', 'MCC', 'Dice',
                    'Jaccard']
            for xx in aSet: aRes[xx] = np.nan
        else:
            aRes['TPR'] = aRes['TPos'] / aRes['GSPos']  # true-positive rate = sensitivity (recall, hit-rate)
            aRes['TNR'] = aRes['TNegSc'] / aRes['GSANeg']  # true-negative rate = specificity
            aRes['FPR'] = aRes['FPos'] / aRes['GSANeg']  # false positive rate (fall-out)
            aRes['FNR'] = aRes['FNeg'] / aRes['GSPos']  # false negative rate (miss rate)
            aRes['FDR'] = aRes['FNeg'] / aRes['GSPos']  # false discovery rate

            aRes['PPV'] = aRes['TPos'] / aRes['TFPos']  # positive predictive value (precision)
            aRes['NPV'] = aRes['TNegSc'] / aRes['TFNeg']  # negative predictive value
            aRes['FDR'] = 1.0 - aRes['PPV']  # false discovery rate
            aRes['FOR'] = 1.0 - aRes['NPV']  # false omission rate
            aRes['Accuracy'] = (aRes['TPos'] + aRes['TNegSc']) / (aRes['GSPos'] + aRes['GSANeg'])  # accuracy

            # aRes['F1'] = 2.0*aRes['TPos'] / ( 2.0*aRes['TFPos'] +aRes['FNeg'] )  # not exactly F1 score which is same as dice and has FPos only once
            aRes['F1'] = 2.0 * aRes['TPos'] / (2.0 * aRes['TPos'] + aRes['FPos'] + aRes['FNeg'])  # same as Dice

            # Matthews correlation coefficient (MCC) :
            aBuf = np.sqrt(aRes['TFPos'] * (aRes['TPos'] + aRes['FNeg']) *
                           aRes['TFNeg'] * (aRes['TNegSc'] + aRes['FPos']))
            if aBuf == 0:
                aRes['MCC'] = np.nan
            else:
                aRes['MCC'] = (aRes['TPos'] * aRes['TNegSc'] - aRes['FPos'] * float(aRes['FNeg'])) / aBuf

            aRes['Dice'] = 2.0 * aRes['TPos'] / (aRes['GSPos'] + aRes['FPos'] + aRes['TPos'])
            aRes['Jaccard'] = 1.0 - (aRes['FPos'] + aRes['FNeg']) / (
                        aRes['TFPos'] + aRes['FNeg'])  # = (FP+FN)/ (FP+FN+TP)

        aRes['_VolGS'] = aRes['GSPos']
        aRes['_VolTarget'] = aRes['TFPos']

    # ----------------------------- add prefix to dict keys
    if aParamSet['keyPrefix']:
        aKeys = list(aRes.keys())
        for xx in aKeys:
            aRes[aParamSet['keyPrefix'] + xx] = aRes.pop(xx)

    return aRes

# ====================
def Islands(fLabelImage, **keywords):
    """apply connected components to labelmap, with optional island removal, return object/island statistics

        fLabelImage: nibabel NIFTI object or numpy array
        returns dictionary with
           'img' : the labelmap image
           'objsizes': list of object labels and their sizes

        keywords:
           'log': None,  # logger object
           'dim': 3 ,# connectivity dimensionality, default =3
           'connectivity': 2 ,# connecrtivity type 1=3D cross, 2=cube w/o corners, 3=full cube
           'minsize': 0,# minimal island size, default = 0 = off
           'splitObjects': False, # flag to run split islands step (on islands > splitIslandIncludeSize)
           'saveRawObjectImage': False ,# if True the original (unsplit) labelmap is returned as aRes['lblraw']
           'splitOpenKernelSize': 3, # kernel for opening to separate islands
           'splitOpenRepeats': 1, # repeats for morph.opening to separate islands
           'splitOpenKernel2D': 0, # flag & axis direction for 2D-opening (1=original axis, 2=flip 0-1, 3 =flip 0-2
           'splitIslandIncludeSize': 100, # min. size threshold for islands to include in separation
           'splitIslandIterationLimit': 100, # ,max.iteration limit for assigning boundary voxels. Should not be reachable. If aborted because of this limit, there will be voxels left unassigned!
           'keepOrigLabels':False # option to skip the connectivity labeling and use the labels in the image provided

     """

    import scipy.ndimage


    aKPar = {'log': None,  # logger object
             'dim': 3,  # connectivity dimensionality, default =3
             'connectivity': 2,  # connecrtivity type 1=3D cross, 2=cube w/o corners, 3=full cube
             'minsize': 0,  # minimal island size, default = 0 = off
             'splitObjects': False,  # flag to run split islands step (on islands > splitIslandIncludeSize)
             'saveRawObjectImage': False,  # if True the original (unsplit) labelmap is returned as aRes['lblraw']
             'splitOpenKernelSize': 3,  # kernel for opening to separate islands
             'splitOpenRepeats': 1,  # repeats for morph.opening to separate islands
             'splitOpenKernel2D': 0,  # flag & axis direction for 2D-opening (1=original axis, 2=flip 0-1, 3 =flip 0-2
             'splitIslandIncludeSize': 100,  # min. size threshold for islands to include in separation
             'splitIslandIterationLimit': 100,
             # ,max.iteration limit for assigning boundary voxels. Should not be reachable. If aborted because of this limit, there will be voxels left unassigned!
             'keepOrigLabels': False
             # option to skip the connectivity labeling and use the labels in the image provided
             }

    aImgData = fLabelImage

    if keywords:
        for xx in keywords: aKPar[xx] = keywords[xx]

    # note for 3D images aKPar['dim'] must be 3, aKPar['connectivity'] can be 1 up to aKPar['dim']
    # aKPar['connectivity']= 3 yields a full 3x3x3 cube (all diagonals)
    # aKPar['connectivity']= 2 yields a full 3x3x3 cube minus the 4 corners
    # aKPar['connectivity']= 1 yields a 3D cross (4-neighbors, no diagonals)

    aStructure = scipy.ndimage.generate_binary_structure(aKPar['dim'], aKPar['connectivity'])
    aRes = {'img': np.zeros(aImgData.shape, dtype=np.int16),
            'lblraw': None
            }

    if aKPar['keepOrigLabels']:
        # this assumes a pre-labeled image, so we skip the connectivity
        aLblBuf = np.unique(aImgData)
        aRes['objnum'] = len(aLblBuf)
        aRes['img'] = np.copy(aImgData)
    else:
        # run connectivity and store result in aRes['img']
        aRes['objnum'] = scipy.ndimage.label(aImgData, aStructure, output=aRes['img'])


    aRes['objsizes'] = np.array(scipy.ndimage.sum(aImgData > 0, aRes['img'], list(range(aRes['objnum'] + 1))))
    # for some datatypes ndimage.sum seems to return a regular list, which below will cause trouble for  aSizeMask = aRes['objsizes'] < aKPar['minsize']. Hence we cast to np.array
    if not any(aRes['objsizes'] > 0):
        # no valid objects found. returning
        return aRes

    # a size filter can be done using scipy.ndimage.labeled_comprehension(input, labels, index, func, out_dtype, default, pass_positions=False)[source], which applies a function to each label. In this case the function would delete the ROI based on size. In this case input and labels would be the same image, index would be the list of labels to process or None to merge all non-zero labels into a single call
    if aKPar['minsize'] > 0:
        # calculate sizes via the label option:
        aSizeMask = np.less(aRes['objsizes'], aKPar['minsize'])
        aRemoveMask = aSizeMask[aRes['img'].astype(np.int16)]
        aRes['img'][aRemoveMask] = 0
        # this will give me a pixel count of objects KEPT:
        aRes['pixkept'] = np.count_nonzero(aRes['img'])
        aRes['pixremoved'] = sum(aRes['objsizes']) - aRes['pixkept']
        # and this will yield an object count of objects KEPT
        aRes['objkept'] = len(set(aRes['img'][~aRemoveMask]))
        # aHist=scipy.ndimage.measurements.histogram(data2, 1, nb_labels, nb_labels, labels=data2)
        # if we removed islands we now have a discontinuous label range
        aLblRemoved = np.where(aSizeMask)[0]
        # relabel:
        aRes['objnum'] = scipy.ndimage.label(aRes['img'], aStructure, output=aRes['img'])
        aRes['objsizes'] = scipy.ndimage.sum(aImgData, aRes['img'], list(range(aRes['objnum'] + 1)))
        aRes['objremoved'] = len(aLblRemoved)

    # first obj. (index 0) is the background. Note that after this the image labels will be the object size index+1 !
    aRes['objsizes'] = aRes['objsizes'][1:]

    aMergeLabels = 1 + np.array(list(range(len(aRes['objsizes']))))
    aMergeSizes = aRes['objsizes']

    # sort in descending order of object size:
    aSortAi = np.argsort(aMergeSizes)  # indices of array sorted
    aSortAi = aSortAi[::-1]  # we want descending sort order
    # object sizes in descending order: aMergeSizes[aSortAi]
    # labels of objects in descending order: aMergeLabels[aSortAi]
    aRes['objsizes'] = aMergeSizes[aSortAi]  # we want descending sort order

    # sorting by object size. Largest object (%i voxels) = label 1. Smallest (%i voxels) = label %i" % (
    aLblBuf = np.zeros(aImgData.shape, dtype=np.int16)
    for ii, xx in enumerate(aSortAi): aLblBuf[aRes['img'] == aMergeLabels[xx]] = ii + 1
    aRes['img'] = aLblBuf

    return aRes
