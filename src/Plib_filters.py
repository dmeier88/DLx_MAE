#! /usr/bin/env python
"""MPlib_Filters: library with image filter functions (MPff_)
    
    Parameters are passed to filter functions as a comma-separated string with key-value pairs,e.g. 'kernel=3,reps=2,...'
    Each function defines which key-value pairs it recognizes and their default values. If a key is not provided in the string, the default value is used. A standard function 'MPlib_Filters.ParseArgString' is used to convert the string into a dictionary. Passing a logger as keyword 'log' will post filter-specific messages to the logger, also use of default values will be logged.
    The argument parser is expecting a dictionary with the supported key-value pairs and for each value a tuple with (min,max,default). The values serve for type casting and proper value checking, i.e if the default values are given as integers, then the input string is parsed to int, e.g. 'kernel':(0,300,0)  will convert to integer and allow values between 0-300 with a default of 0, vs. 'distance':(-np.inf,np.inf,1.0), will cast to float and allow values from -infinity to +infinity with a default of 1.0. See MPlib_Filters.ParseArgString for more details.
    The default syntax for all filter functions is:
        data2=MPff_MyFilterName(data1, aFilterArgString,**keywords):
    where data1 is the (numpy) image data, and aFilterArgString is the raw parameter string.
    
    In general the function will consume the data1 if possible, i.e. try avoid allocating a new copy. Thus data2 returned may or may not point to the same numpy object as data1. The caller should assume data1 to be consumed and continue working with data2 only.
    Most functions operate on the image data only. There are a few that require meta-info (e.g. voxel dimensions) which is taken from the header. Those functions support passing the header info as keyword. Only the data is returned. Modifications to the header are done in-place
    
    FilterSeries Variables:
    
    All MPff_ functions defined in MPlib_Filters are available to the MPlib_Image.ApplyFilterSeries function, which executes
    a series of filter functions in memory without generating intermediate files. The basic mechanism is that the result
    of step N-1 is passed to step N. To permit more complex filter pipelines with multiple inputs, the filter series supports
    user-defined variables, which are managed via special functions:
        MPff_vardef: store current data1 image in user-defined variable
        MPff_varload: recall user defined variable into current data1
        MPff_varclear: clear a user-defined variable
        MPff_vareval: evaluate an expression composed of user-defined variables, e.g. '(X+Y)*Z'
    This requires passing a dictionary containing all the user variables as 'var' keyword to the filter functions above.
    See MPlib_Image.ApplyFilterSeries and MPff_vardef etc. for more details.
    
    USAGE:
    import MPlib_Fiters;
    aParDict = MPlib_Filters.ParseArgString('dim=0, slice=-22--12',template={ 'dim': 0, 'slice': ()})
    RELOAD:
    import importlib
    importlib.reload(MPlib_Filters)
    to setup an interactive stream logger only:
        [aLogHandlerID,aLog]=MPlib_Log.initLogger('MyLogger',level='info', handlers='stream',mainlevel='debug')
        Plib_log.logMsg(aLog,'Hi','info')


"""
# 2018-10-18: "applyorientation" function removed/deprecated. Out of scope
#              "labelrange" and "labelextract" merged into "label"

import Plib_log
import Plib_nifti
import numpy as np

# =============================================================
# =============================================================
def MPff_binary_fill_holes(data1, aFilterArgString,**keywords):
    """fill holes not connected to image edge.
        based on scipy.ndimage.morphology.binary_fill_holes. Use with (before) selmedian to fill holes
        'kernel=0'  size of 3D kernel (0),
        'out=1'     label to fill holes with (1)
        'target=()' labels to apply filling to (omit for entire image)
        '2d=0'      flag (0,1) to apply in 2D vs. 3D (0)
    """
    #  Use with (before) selmedian to fill holes
    import scipy.ndimage
    
    fLogger=None
    aKernel=None
    
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'kernel':(0,300,0) ,'out':(-np.inf,np.inf,1), 'target': (-np.inf,np.inf,[]),'2d':(0,1,0)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    if aParDict['target']: aMask=ROIBuild(data1,aParDict['target'] )
    else: aMask=data1
    # places fill-mask into data2

    if aParDict['kernel']>0:
        aFKernel=KernelBuild(aParDict['kernel'],K2D=aParDict['2d'])

    #data2=scipy.ndimage.morphology.binary_fill_holes(aMask,structure=aKernel)
    data2 = scipy.ndimage.morphology.binary_fill_holes(aMask)

    aBuf = np.logical_and(~aMask,data2) # only the holes
    data1[aBuf] = aParDict['out']
    aCount = np.count_nonzero(aBuf)
    aLogStr = "replaced %i voxels (in ROI of size %i) with value %i" % (aCount,np.count_nonzero(aMask), aParDict['out'])
    Plib_log.logMsg(fLogger,aLogStr,'info')

    return data1

# =============================================================
# =============================================================
def MPff_cast(data1, aFilterArgString,**keywords):
    """cast to new  datatype. Note this affects only the data array and does not update the image header
        'type=short' : datatype
        ('ushort','int','int8','int16','int32','uint','uint8','uint16','uint32','float','float32','float64','int16')
    """

    fLogger=None
    fUpdateHeader=False
    fHeader=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    
    # ToDo: support optional update of header also

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'type': ('short','ushort','int','int8','int16','int32','uint','uint8','uint16','uint32','float','float32','float64','int16') }
              
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    aNewType = Plib_nifti.NiftiDataType(aParDict['type'])
    aNewNPTypeString = aNewType[0].split(',')[0]
    #  ---------- get the numpy datatype from the string:
    try: aNPType = np.dtype(aNewNPTypeString)
    except:
        Plib_log.logMsg(fLogger, "no matching numpy datatype for %s. Not changed." % (aNewNPTypeString), 'warning')
        return data1
    else:
        return data1.astype(aNPType)

# =============================================================
# =============================================================
def MPff_ceil(data1, aFilterArgString,**keywords):
    """ceil to integer. Args : none"""
    return np.ceil(data1)
# =============================================================
# =============================================================
def MPff_clear(data1, aFilterArgString,**keywords):
    """clear data array. Args : none"""
    data1[:]=0
    return data1
# =============================================================
# =============================================================
def MPff_clip(data1, aFilterArgString,**keywords):
    """clips values above or below a min/max threshold
    'min=0'   will replace: img(img<0)=0
    'max=255'  will replace img(img>255)=255.
    """

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'min': (-np.inf,np.inf,-np.inf),'max':(-np.inf,np.inf,np.inf)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    aLogStr=""
    
    if aParDict['min']>-np.inf:
        aMask=data1<aParDict['min']
        data1[aMask]=aParDict['min']
        aLogStr+="clipped %i voxels <%.2f" %(np.count_nonzero(aMask),aParDict['min'])
    
    if aParDict['max']<np.inf:
        aMask=data1>aParDict['max']
        data1[aMask]=aParDict['max']
        if aParDict['min']>-np.inf: aLogStr+=" and"
        else: aLogStr+="clipped"
        aLogStr+=" %i voxels >%.2f" %(np.count_nonzero(aMask),aParDict['max'])

    Plib_log.logMsg(fLogger,aLogStr,'info')
    return data1

# =============================================================
# =============================================================
def MPff_close(data1, aFilterArgString,**keywords):
   """3D binary morphological closing.
       see MPff_morph for details
   """
   return MPff_morph(data1, aFilterArgString,**keywords)

# =============================================================
# =============================================================
def MPff_nearestby(data1, aFilterArgString,**keywords):
    """relabel ROI X ('target') within distance Y of labels Z1,Z2,... ('near') to label X+('offset')
    this is the same as MPff_nearby but it considers multiple reference distances ('near') and selects the smallest
    (or largest if distance<0).
    Note that the interpretation of 'near' differs from MPff_nearby: here we expect >1 labels, which are treated each
    as separate ROI competing based on distance to the target. in MPff_nearby all 'near' labels are merged into a single reference ROI
    Also because the output label changes based on the winning ROI, there is no 'out' parameter, but an 'offset', so the output label is
    the label of the winning (closest,farthest) ROI + offset
        'target=()' : label value(s) of ROI object to relabel
        'distance=1.0': distance (>0: closer  than, <0 : farther  than), i.e. negative distance threshold is interpreted as > (must be farther than) vs positive distance as < (closer than)
        'near=()': label values of ROI objects to which distance is measured, must provide >1, otherwise use MPff_nearby if only 1 label
        'offset=100':  label offset to apply to the label of the closest/farthest ref. label, e.g. if target voxel is closest to label Z then the new label is 100+Z
        'use_voxdim=1': flag (0,1) to use header voxel info (for non-isotropic data) to build the Euclidian distance map.
    e.g nearestby, target=(2,41), near=(1-5), offset=1000
    """
    import scipy.ndimage

    fLogger=None
    fHeader=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'header' in keywords: fHeader=keywords['header']

    # ---- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'target': (-np.inf,np.inf,[]),'distance':(-np.inf,np.inf,1.0),'offset':(-np.inf,np.inf,1000),
                   'near': (-np.inf,np.inf,[]),'use_voxdim': (0,1,1)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    # ----  verify that for the near labels we have multiple ROIs, at least 2
    if not aParDict['near'] or len(aParDict['near'])<2:
        Plib_log.logMsg(fLogger, "MPff_nearestby: expected 'near' parameter to have at least 2 labels, but got: %s" %aFilterArgString   , 'error')
        return data1

    # ---- build target (multiple labels here are grouped into a single ROI)
    if aParDict['target']: aTargetROI=ROIBuild(data1,aParDict['target'])
    else: aTargetROI=data1

    # ---- for the near labels we have multiple ROIs, one for each label
    aNearROI=[ROIBuild(data1,[xx]) for xx in aParDict['near']]
    for ii,xx in enumerate(aNearROI):
        Plib_log.logMsg(fLogger, 'MPff_nearestby: ref ROI %i of %i (label %i): %i voxels' %(ii+1,len(aNearROI),int( aParDict['near'][ii]), np.count_nonzero(xx) )  , 'info')

    # ---- consider voxel dimensions when calculating EDT:
    aSamplingDim=None
    if aParDict['use_voxdim']:
        if fHeader: aSamplingDim=fHeader['pixdim'][1:4] # voxel dimensions
        else:
            Plib_log.logMsg(fLogger, 'MPff_nearby: use_voxdim flag is set, but no image header is available. ignoring voxel dimensions.'  , 'warning')

    # ---- EDT map is 4D, stacked along axis 0
    aEDTx_Dim=tuple([len(aNearROI)])+data1.shape
    aEDTx=np.zeros(aEDTx_Dim)

    # ---- build EDT map
    for ii, xx in enumerate(aNearROI):
        Plib_log.logMsg(fLogger, 'MPff_nearby: building EDT %i of %i for label %i' %(ii+1,len(aNearROI),aParDict['near'][ii])  , 'info')
        aEDTbuf=scipy.ndimage.distance_transform_edt(~xx,sampling=aSamplingDim)
        aEDTx[ii, :, :, :]=aEDTbuf
    if aParDict['distance'] < 0:
        ai=np.argmax(aEDTx,axis=0)
        aDist = np.max(aEDTx, axis=0)
    else:
        ai=np.argmin(aEDTx,axis=0)
        aDist=np.min(aEDTx,axis=0)

    # ---- fill with corresponding label
    aRes=np.copy(ai) # must have copy since aRes changes in loop:
    for ii in range(len(aNearROI)): aRes[ai == ii] = aParDict['near'][ii]+aParDict['offset']

    # ---- mask with targetROI and distance within specified limit
    if aParDict['distance'] < 0:
        aMask = np.logical_and(aTargetROI, aDist > (-aParDict['distance']))
    else:
        aMask = np.logical_and(aTargetROI, aDist < aParDict['distance'])

    # ---- apply mask together with target label
    data1[aMask>0]=aRes[aMask>0]

    # ---- report stats
    for xx in aParDict['near']:
        aOutval=xx+aParDict['offset']
        Plib_log.logMsg(fLogger, '%i target voxels found nearest label %i, relabeled to %i' %(np.count_nonzero(aRes[aMask]==aOutval),xx,aOutval), 'info')

    return data1

# =============================================================
# =============================================================
def MPff_nearby(data1, aFilterArgString,**keywords):
    """relabel label X ('target') within distance Y of label Z ('near') to label N('out')
        'target=()' : label value(s) of ROI object to relabel
        'distance=1.0': distance (>0: closer  than, <0 : farther  than), i.e. negative distance threshold is interpreted as > (must be farther than) vs positive distance as < (closer than)
        'near=()': label value(s) of ROI object to which distance is measured
        'out=99': new label value assigned to matching voxels
        'use_voxdim=1': flag (0,1) to use header voxel info (for non-isotropic data) to build the Euclidian distance map.
     """
    import scipy.ndimage

    fLogger=None
    fHeader=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'header' in keywords: fHeader=keywords['header']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'target': (-np.inf,np.inf,[]),'distance':(-np.inf,np.inf,1.0),'out':(-np.inf,np.inf,99),'near': (-np.inf,np.inf,[]),'use_voxdim': (0,1,1)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    if aParDict['target']: aTargetROI=ROIBuild(data1,aParDict['target'])
    else: aTargetROI=data1
    
    if aParDict['near']: aNearROI=ROIBuild(data1,aParDict['near'])
    else: aNearROI=data1

    #  --- consider voxel dimensions when calculating EDT:
    aSamplingDim=None
    if aParDict['use_voxdim']:
        if fHeader: aSamplingDim=fHeader['pixdim'][1:4] # voxel dimensions
        else:
            Plib_log.logMsg(fLogger, 'MPff_nearby: use_voxdim flag is set, but no image header is available. ignoring voxel dimensions.'  , 'warning')

    aEDT=scipy.ndimage.distance_transform_edt(~aNearROI,sampling=aSamplingDim)
    if aParDict['distance']<0: aBuf= np.logical_and(aTargetROI,aEDT>(-aParDict['distance']) )
    else: aBuf= np.logical_and(aTargetROI,aEDT<aParDict['distance'] )
    aVoxRelblCount = np.count_nonzero(aBuf) # size of area changed
    aRefSizeCount = np.count_nonzero(aTargetROI) # total ROI size (for %)

    # report the range of distances observed:
    aDistMin=np.min(aEDT[aTargetROI])
    aDistMax=np.max(aEDT[aTargetROI])

    # relabel:
    if aVoxRelblCount>0: data1[aBuf]=aParDict['out']

    aLogStr = "relabeled %i voxels (%.1f%% of target ROI) to label %i. range was: %.2f - %.2f " % (aVoxRelblCount,100.*float(aVoxRelblCount)/aRefSizeCount,aParDict['out'],aDistMin,aDistMax)
    Plib_log.logMsg(fLogger, aLogStr, 'info')

    return data1

# =============================================================
# =============================================================
def MPff_connect(data1, aFilterArgString,**keywords):
    """applies 3d connectivity, also used as island removal filter. Labels each object in the image with an individual
    label, in order of size (i.e. label 1 will be the largest object)
        'connectivity=2' type of connectivity kernel (as used by scipy.ndimage.label) 
            'connectivity=3' yields a full 3x3x3 cube (all diagonals), 27 voxels total
            'connectivity=2' yields a full 3x3x3 cube minus the 8 corners, 19 voxels total
            'connectivity=1' yields a 3D cross, i.e. a 2D cross with 1 center vox each in adjacent planes, i.e. 7 voxels total (4-neighbors
        'dimensions=3': treat input data as 1D 2D or 3D
        'minsize=0: optional island filter. Removes objects smaller than minsize
        'maxsize=inf': optional island filter. Removes objects larger than maxsize
    """
    #  3rd argument is min. object size
    # note that the behavior is undefined when feeding non-labelmaps (int. images)
    # note MPff_island calls MPff_connect
    import scipy.ndimage
    
    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']

    # --- convert & verify args, type and range (min,max,default):
    # note: we use default values 0 of minsize and maxsize to mean: "no limit"

    # catch case of empty array with no objects:
    # scipy.ndimage.sum behaves fdifferently in newer versions (after 0.13) which leads to an empty array of aObjectSizes
    # and then an exception trying to calculate max of an empty array. We catch this case and return the original data
    if len(np.unique(data1))<2:
        Plib_log.logMsg(fLogger,"connectivity filter: no objects in original data. returning original data." ,'info')
        return data1


    aMaxVox=np.prod(data1.shape)
    fArgTemplate={ 'connectivity': (1,3,2),'dimensions':(1,3,3),'minsize':(0,aMaxVox,0),'maxsize':(0,aMaxVox,0)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    # use connect also as island removal filter. 3rd argument is min. object size
    # note that the behavior is undefined when feeding non-labelmaps (int. images)
    aConnectivity=aParDict['connectivity']
    aDimensions=aParDict['dimensions']
    aMinSize = int(float(aParDict['minsize']))
    # note for 3D images aParDict['dimensions'] must be 3, aParDict['connectivity'] can be 1 up to aParDict['dimensions']
    # aParDict['connectivity']= 3 yields a full 3x3x3 cube (all diagonals), 27 vox total
    # aParDict['connectivity']= 2 yields a full 3x3x3 cube minus the 8 corners, 19 vox total
    # aParDict['connectivity']= 1 yields a 3D cross, i.e. a 2D cross with 1 center vox each in adjacent planes, i.e. 7 vox total (4-neighbors, no diagonals)
    
    # optional minimal size: we implement this as option for efficiency, but also possible as separate island filter step

    aStructure=scipy.ndimage.generate_binary_structure(aParDict['dimensions'],aParDict['connectivity'] )
    data2=np.zeros(data1.shape,dtype=np.uint16)
    nb_labels = scipy.ndimage.label(data1,aStructure,output=data2)
    aObjectSizes = scipy.ndimage.sum(data1, data2, list(range(nb_labels + 1)))
    # NOTE: KEEP first entry for label 0, because indices start at 1 (see below)
    aSizeStats={'min': np.min(aObjectSizes[1:]), 'max': np.max(aObjectSizes[1:]) ,
                'mean': np.mean(aObjectSizes[1:]), 'std': np.std(aObjectSizes[1:]),
                'median': np.median(aObjectSizes[1:]) }
    Plib_log.logMsg(fLogger,"%iD connectivity type %i: found %i objects with size stats (mean,stdev,median,min-max) = (%.2f, %.2f,%.2f,%.2f-%.2f )"
                     %(aParDict['dimensions'],aParDict['connectivity'],nb_labels,
                       aSizeStats['mean'],aSizeStats['std'],aSizeStats['median'],aSizeStats['min'],aSizeStats['max']) ,'info')
    
    # a size filter based on dimensions rather than voxel counts can be implemented using scipy.ndimage.find_objects(input, max_label=0)[source],
    # which returns the bounding box for each object. Note that this deviates from voxel counts as objects get narrow,
    # e.g. a line may return a cube with it as the spatial diagonal, so this may not be 100% reliable to enforce that objects must have a
    # minimal width in any direction (neither does voxel count). We need the objects principal axes for that.

    # a size filter can be done using scipy.ndimage.labeled_comprehension(input, labels, index, func, out_dtype, default, pass_positions=False)[source],
    # which applies a function to each label. In this case the function would delete the ROI based on size.
    # In this case input and labels would be the same image, index would be the list of labels to process or None to merge all non-zero labels into a single call
    if aParDict['minsize']>0 or aParDict['maxsize']>0:
        # e.g. aParDict['minsize']=5 means only islands >=5 voxels are kept, aParDict['maxsize']=5 means only islands <=5 voxels are kept
        # calculate sizes via the label option:
        # note that the 1st element in aObjectSizes is always 0 and must be excluded (otherwise obj. count is wrong for aParDict['minsize']<0
        # we can't clip the array because indices (labels) start at 1.
        aSizeMask=None
        aLogStr="island removal: "
        if aParDict['minsize']>0:
            aSizeMask = aObjectSizes < aParDict['minsize']
            aLogStr+="objects > %i" %(aParDict['minsize'])
        
        if aParDict['maxsize']>1:
            if aSizeMask!=None:
                #aSizeMask= aSizeMask and aObjectSizes > aParDict['maxsize']
                aSizeMask= np.logical_and(aSizeMask, aObjectSizes > aParDict['maxsize'])

                aLogStr+=" and < %i" %(aParDict['maxsize'])
            else:
                aSizeMask= aObjectSizes > aParDict['maxsize']
                aLogStr+="objects < %i" %(aParDict['maxsize'])
        aRemoveMask = aSizeMask[data2.astype(np.int16)]
        data2[aRemoveMask] = 0
        # pixel count of objects removed:
        aPixelCounterRemoved=sum(aObjectSizes[aSizeMask])

        # and this will yield an object count of objects KEPT:
        aObjCounterKept=len(set(data2[~aRemoveMask]))
        # for aParDict['minsize']<0 we should not count the 0 label:
        if aParDict['maxsize']>1:
            aObjCounterKept-=1
        aHist = scipy.ndimage.measurements.histogram(data2, 1, nb_labels, nb_labels, labels=data2)
        aLogStr+=': %i (out of %i) objects removed, %i (out of %i) voxels,i.e. removed %.1f%% of objects and %.1f%% of voxels' %(nb_labels-aObjCounterKept,nb_labels,aPixelCounterRemoved,sum(aObjectSizes) , 100.0*(nb_labels-aObjCounterKept)/nb_labels, 100.0*(aPixelCounterRemoved/sum(aObjectSizes)))

    else:
        aHist=scipy.ndimage.measurements.histogram(data2, 1, nb_labels, nb_labels, labels=data2)
        aLogStr='connectivity: %i objects found, size range %i - %i voxels, median size = %i' %(nb_labels,aSizeStats['min'],aSizeStats['max'],aSizeStats['median'] )

    Plib_log.logMsg(fLogger, aLogStr, 'info')
    # -- sort by size
    # largest object will be label 1
    # labels are now discontinuous and not in order. We sort by size and relabel:
    aUniqueLabels=np.unique(data2)[1:]
    aObjSizesKept=aHist[aUniqueLabels.astype(np.int16)-1] # histogram index matches label
    # we can now sort the aObjSizesKept and with that index list relabel:
    aJointList=list(zip(aUniqueLabels,aObjSizesKept))
    aJointListSorted=sorted(aJointList,reverse=True,key=lambda objsize: objsize[1])

    # -- copy back the labels we keep:
    data1=np.zeros(data2.shape)
    for kk,yy in enumerate(aJointListSorted): data1[data2==yy[0]]=kk+1

    return data1


# =============================================================
# =============================================================
def MPff_diameter2d(data1, aFilterArgString,**keywords):
    """relabel objects where the dimension in a predefined plane (x,y,z) is inside/outside a given range,e.g. mark all objects that in any axial slice are smaller than 2cm. NOTE: this is an object-based filter, i.e. it expects a labelmap that has been processed for connectivity where each object has a separate label.
        NOTE: the entire object is relabeled. Not just the matching slice. So using a new label 0 this can be used to filter all non-matching lesions.
        keyword: header = nifti image header (nibabel, dict)

        'ijk=2': plane index (1,2,3 = x,y,z i.e. i,j,k array index, disregarding physical orientation)
        'min=20': min. of distance range (object 2D size)
        'max=20000': max. of distance range
        'label_match=99': label value to assign to matches (label -1 = leave unchanged)
        'label_nonmatch=0': label value to assign to objects NOT matching criteria (label -1 = leave unchanged)
        'use_voxeldim=1': flag to consider voxel dimensions (anisotropy)
        e.g. diameter2D,ijk=3, min=20,max=20000,label=3 : will relabel all objects  that are >20 voxels in diameter in axial (ijk=3) plane to label 3.
        e.g. diameter2D,ijk=1, min=0,max=200,label=4 : will relabel all objects  that are <200 voxels in diameter in sagittal (ijk=1) plane to label 4.
    """

    # update 2019-04-08: change 'label' to 'label_match' and 'label_nonmatch' and use labelvalue of -1 as default to indicate to leave label unchanged. include 'cdim' and 'ctype' parameters to run connectvity locally (vs. receiving pre-processed) but return original labels. This will enable to receive any labelmap with arbitrary values but relabel indiv. objects without destroying the initial label values
    # use ctype=0 as flag to NOT run connectivity?
    
    
    # aux. routines, used by diameter2d, to calculate max distance in point-cloud
    def get_msd_matrix(P, Q, axis=None):
        return np.asarray([sqnorm(p - Q, axis=axis) for p in P])
    def sqnorm(v, axis=None):
                return np.sum(v*v, axis=axis)

    fLogger=None
    fImgHeader=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'header' in keywords: fImgHeader=keywords['header']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'ijk': (1,3,2), 'min': (0.0,1e16,20),'max': (0.0,1e16,20000), 'label_match': (-1,32000,-1),
                   'label_nonmatch': (-1,32000,-1) , 'use_voxeldim': (0,1,1),'ctype':(1,3,0),'cdim':(1,3,3),
                   'voxeldiag': (0,1,1), 'exclude':(-np.inf,np.inf,[])}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    fSlicePlane=aParDict['ijk'] # user provided 2D slice dimension (0,1,2 for x,y,z)
    fDistRange=[aParDict['min'],aParDict['max']] # user provided range of max. object 2D size
    fMatchLabel=int(aParDict['label_match'])
    fNonMatchLabel=int(aParDict['label_nonmatch'])
    aUseVoxelDim=aParDict['use_voxeldim']  # user provided flag to use voxel dimensions


    # we can make by default the matches to have tge given label and the non-matches the label-1. Thus setting label=1 can be used to filter and label 2 to keep
        # pipeline: 1. run 2 erosion passes and subtract the result from the original. This will leave only margin pixels
        #           2. convert all nonzero pixels to (x,y) pairs. Loop over all pairs & find max. distance
        #           3. if max. distance is within range, stop and relabel entire region with label K
        #           4. if not continue with next slice
        #           5. if all slices are negative, label entire region as K-1
        #  the erosion is merely an efficiency move, but may not be as effective if processing the entire slice,
        #  so possibly extracting the box of the region first is more efficient.
        #  parameters: slice dimension, obj. size range (min,max),match label  voxelsize flag,
        #
        
    # copy of the input data: will be output. We can't relabel data1 directly,
    # because the new label will probably conflict with the object labels
    if aParDict['ctype']>0:
        # run our own connectivity but use original as basis for relabeling
        data2=np.copy(np.round(data1))
        if aParDict['exclude']:
            Plib_log.logMsg(fLogger, 'diameter2D:  excluding labels: %s' %str(aParDict['exclude']), 'info')
            for xx in aParDict['exclude']: data1[data1==xx]=0
        data1=MPff_connect(data1, 'connectivity=%i, dimensions=%i'%(aParDict['ctype'],aParDict['cdim']),log=fLogger)
        Plib_log.logMsg(fLogger, 'diameter2D:  running internal connectivity' , 'info')
    else: data2=np.copy(data1)
    # get labels of all objects:
    aObjects=np.unique(data1)[1:]
    Plib_log.logMsg(fLogger, 'diameter2D: objects found: %i ' %(len(aObjects))  , 'info')

    import MPlib_FileIO
    aTmpNII=Plib_nifti.makeNifti(data1,header=fImgHeader)


    aVoxDim=np.ones(3) # default 1,1,1 voxel (i.e. ignore voxel dimensions)
    if aUseVoxelDim:
        if fImgHeader: aVoxDim=fImgHeader['pixdim'][1:4] # voxel dimensions
        else:
            Plib_log.logMsg(fLogger, 'MPff_diameter2d: use_voxdim flag is set, but no image header is available. ignoring voxel dimensions.'  , 'warning')

    # get slices indices of 2D slices to look at:
    # get indices of in-plane dimension (i.e. NOT the slice plane):
    aiInPlane=list(set([0,1,2])-set([fSlicePlane]))
    a2DVoxDim=[aVoxDim[aiInPlane[0]],aVoxDim[aiInPlane[1]]]
    if aParDict['voxeldiag']>0: a2DVoxSize=np.linalg.norm(a2DVoxDim) # pixel diagonal is max. extent
    else: a2DVoxSize=np.mean(a2DVoxDim)

    Plib_log.logMsg(fLogger, 'MPff_diameter2d: 2d voxel size determined as: %.4f' %a2DVoxSize  , 'info')

    aRelabelCount={'match':0,'non-match':0}
    for ii,xx in enumerate(aObjects):
        # get all object point coordinates ijk, i.e. 3 vectors each for i,j,k, respectively
        # each is multiplied with the respective voxel dimension:
        aObjMask=data1==xx
        ijk=[ aVoxDim[mm]*yy for mm,yy in enumerate(np.nonzero(aObjMask))]
        aiSlice=np.unique(ijk[fSlicePlane])
        
        # re-shuffle ijk such that slice plane is = 2
        a3DPts=np.vstack((ijk[aiInPlane[0]],ijk[aiInPlane[1]],ijk[fSlicePlane]))
        aMatch=False
        for yy in aiSlice:
            # get points as np array
            a2DPts=np.transpose(np.squeeze(a3DPts[:2,np.where(a3DPts[2,:]==yy)]))
            # special case of 1 pixel only: can't compute distances, becomes 0 by default:
            if len(a2DPts.shape)<2: aMaxDist=0
            else:
                # find max distance between all pairs (see Haussdorff_4Pts)
                aMMDist = get_msd_matrix(a2DPts,a2DPts, axis=1)
                aMaxDist=np.max(np.amax(aMMDist, axis=0)**0.5)
            #if any of these distances are within the range specified, we have a match
            if aMaxDist>=fDistRange[0] and aMaxDist<=fDistRange[1]:
                Plib_log.logMsg(fLogger, 'match for object label %i in slice %.2f (%i)  (max.dist=%.2f)' %(xx,yy,yy/aVoxDim[fSlicePlane],aMaxDist), 'info')
                aMatch=True
                break
        if aMatch:
            if fMatchLabel>=0:
                data2[aObjMask]=fMatchLabel
                aRelabelCount['match']+=1
                Plib_log.logMsg(fLogger, 'MPff_diameter2d: relabeled matching object %i (%i slices)  to label %i'
                                 %(ii+1,len(aiSlice),fMatchLabel), 'info')

        else:
            if fNonMatchLabel>=0:
                data2[aObjMask]=fNonMatchLabel
                aRelabelCount['non-match']+=1
                Plib_log.logMsg(fLogger, 'MPff_diameter2d: relabeled non-matching object %i (%i slices)  to label %i'
                                 %(ii+1,len(aiSlice),fNonMatchLabel), 'info')

    if fMatchLabel>=0:
        Plib_log.logMsg(fLogger, 'MPff_diameter2d: relabeled matching %i (out of %i) objects with 2D slices (dim %i) within size range %.2f-%.2f as label %i' %(aRelabelCount['match'],len(aObjects), fSlicePlane,fDistRange[0],fDistRange[1],fMatchLabel), 'info')
    if fNonMatchLabel>=0:
         Plib_log.logMsg(fLogger, 'MPff_diameter2d: relabeled  %i non-matching objects as label %i' %(aRelabelCount['non-match'],fNonMatchLabel), 'info')

    return data2


# =============================================================
# =============================================================
def MPff_dilate(data1, aFilterArgString,**keywords):
    """3D morphological dilation.
        see MPff_morph for details.
     """
    return MPff_morph(data1, aFilterArgString,**keywords)

# =============================================================
# =============================================================
def MPff_edt(data1, aFilterArgString,**keywords):
    """Euclidian Distance Transform. Calculates for all nonzero points the distance to the closest zero level.
        'use_voxdim=1': flag to consider voxel dimensions (anisotropy)
        keyword: hdr = nifti image header (nibabel, dict)
    """

    import scipy.ndimage
    
    fLogger=None
    fImgHeader=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'header' in keywords: fImgHeader=keywords['header']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'use_voxdim': (0,1,1)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    aVoxDim=np.ones(3) # default 1,1,1 voxel (i.e. ignore voxel dimensions)
    if aParDict['use_voxdim']:
        if fImgHeader: aVoxDim=fImgHeader['pixdim'][1:4] # voxel dimensions
        else:
            Plib_log.logMsg(fLogger, 'MPff_edt: use_voxdim flag is set, but no image header is available. ignoring voxel dimensions.'  , 'warning')

    # if anisotropy is >20% and aUseVoxelDim==False we issue a warning:
    aAnisotropy=1-np.max(aVoxDim/np.min(aVoxDim))
    if  aAnisotropy>0.2:
        Plib_log.logMsg(fLogger,"voxel anisotropy is %.f%%; for anisotropic data, use of  'use_voxdim=1' is recommended" %(100.*aAnisotropy),'warning')

    aSamplingDim=None
    if aParDict['use_voxdim']: aSamplingDim= aVoxDim
    data2 = np.zeros(data1.shape, dtype=np.float64) # distances MUST be float64
    scipy.ndimage.distance_transform_edt(data1,distances=data2,sampling=aSamplingDim)

    Plib_log.logMsg(fLogger,"euclidian distance transform (EDT). Note: output is type float64. range=%.1f - %.1f" %(np.min(data1),np.max(data1)),'info')
    return data2



# =============================================================
# =============================================================
def MPff_erode(data1, aFilterArgString,**keywords):
    """3D binary morphological erosion.
        see MPff_morph for details
        """
    return MPff_morph(data1, aFilterArgString,**keywords)

# =============================================================
# =============================================================
def MPff_extractchannel(data1, aFilterArgString,**keywords):
    """extract subvolume/channel (dim 3) from 4D image
        'channel=0': index to extract
        see: MPff_slice for more generic version
    """

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    
    # --- convert & verify args, type and range (min,max,default):
    aOrigShape=data1.shape
    if data1.ndim<4:
        Plib_log.logMsg(fLogger,'expected 4D image. received: %s' %(str(aOrigShape)),'warning')

    fArgTemplate={ 'channel': (0,aOrigShape[3],0)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    data1 = data1[:,:,:,aParDict['channel']]
    Plib_log.logMsg(fLogger,'MPff_extractchannel: use channel %i. new shape %s' %(aParDict['channel'],str(data1.shape)),'info')
    

    return data1

# =============================================================
# =============================================================
def MPff_fill(data1, aFilterArgString,**keywords):
    """binary hole filling. runs kernel to fill holes in binary mask (applies ndimage.binary_fill_holes)
        'kernel=3': kernel size (default=3)
        'reps=1': number of repetitions
        'target=': (optional) specific target label
        'fillwith=': (optional) label value to fill holes with
     """

    import scipy.ndimage
    
    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'kernel': (1,300,3),'reps':(1,5000,1),'target':(-np.inf,np.inf,None), 'fillwith': (-np.inf,np.inf,None)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    
    #aFKernel=np.ones((aParDict['kernel'],aParDict['kernel'],1))
    aKernel=KernelBuild(aParDict['kernel'])
    if aParDict['target']:
        aBuf00=np.copy(data1)
        data1=data1==aParDict['target']
    for kk in range(aParDict['reps']):
        if kk<1: data2=scipy.ndimage.binary_fill_holes(data1,structure=aKernel)
        else:
            scipy.ndimage.binary_fill_holes(data2,structure=aKernel,output=data1)
            aBuf=data2; data2=data1; data1=aBuf; aBuf=[]
        aLogStr="binary hole filling size %f, %i.pass. NZC=%i" %( aParDict['kernel'], kk+1,np.count_nonzero(data2))
        Plib_log.logMsg(fLogger,aLogStr,'info')

    if aParDict['target']:
        if aParDict['fillwith']: aBuf00[data2>0]=aParDict['fillwith']
        else: aBuf00[data2>0]=aParDict['target']
        return aBuf00
    else:
        if aParDict['fillwith']:
            data2[data2!=data1]=aParDict['fillwith']
        return data2

# =============================================================
# =============================================================
def MPff_fill2d(data1, aFilterArgString,**keywords):
    """binary hole filling. runs kernel to fill holes in binary mask (applies ndimage.binary_fill_holes)
        'kernel=3': kernel size (default=3)
        'axis=2': axis/direction to process
        'fillwith=': (optional) label value to fill holes with
     """
    import scipy.ndimage

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'kernel': (1,300,None),'axis':(0,data1.ndim,data1.ndim-1), 'fillwith': (-np.inf,np.inf,None)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    # to allow arbitrary axes/dimensions we would first shiftdim the desired axis to axis 0, run the filling, then shift back
    if aParDict['axis']>2:
            Plib_log.logMsg(fLogger, "axes/dimensions>3 are not supported. returning unfiltered." , 'warning')
            return data1

    data2 = np.copy(data1)

    if aParDict['axis']==0:
        for zz in range(data1.shape[0]): data2[zz,:,:]=scipy.ndimage.binary_fill_holes(data1[zz,:,:],structure=aParDict['kernel'])
    if aParDict['axis']==1:
        for zz in range(data1.shape[1]): data2[:,zz,:]=scipy.ndimage.binary_fill_holes(data1[:,zz,:],structure=aParDict['kernel'])
    if aParDict['axis']==2:
        for zz in range(data1.shape[2]): data2[:,:,zz]=scipy.ndimage.binary_fill_holes(data1[:,:,zz],structure=aParDict['kernel'])

    aVoxChange=np.count_nonzero(data2!=data1)
    Plib_log.logMsg(fLogger, "2D hold filling along axis %i: changed %i voxels" % (aParDict['axis'],aVoxChange), 'info')

    if aParDict['fillwith']: data2[data2!=data1]=aParDict['fillwith']
    return data2


# =============================================================
# =============================================================
def MPff_floor(data1, aFilterArgString,**keywords):
    """numerical floor (remove non-integer portion)
    parameters: none
    """

    return np.floor(data1)

# =============================================================
# =============================================================
def MPff_gauss(data1, aFilterArgString,**keywords):
    """isotropic 3D Gauss filter.
         'sigma=1.0'   stdev. of Gauss function (default =1.0)
         'reps=1'      number of repetitions (default=1)
         'order=0'     (optional) derivative order.  1st or 2nd derivative of Gaussian
        """

    # isotropic 3D Gauss filter. Args: reps=2, sigma=1.2 (Gaussian stdev ), order=0
    # NOTE: if data1 is of type int, it will be cast to float32
    # order=1,2 will use 1st or 2nd derivative Gaussian
    # details on: https://docs.scipy.org/doc/scipy-0.16.1/reference/generated/scipy.ndimage.filters.gaussian_filter.html
    
    import scipy.ndimage
    
    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'reps': (0,1000,1), 'sigma':(0.0,100.0,1.0), 'order':(0,2,0)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    # if sigma is a list>1, we expect 3 values for anisotropic gauss filtering

    # --- cast to float
    if not ( np.issubdtype(data1.dtype ,np.float32) or  np.issubdtype(data1.dtype ,np.float64) ):
        Plib_log.logMsg(fLogger,"data array is int. Will cast to float32." ,'warning')
        data1=data1.astype(np.float32,copy=False)

    # -- check dimension match for anisotropic filtering:
    if isinstance(aParDict['sigma'],list) and len(aParDict['sigma'])!=data1.ndim:
        Plib_log.logMsg(fLogger,"for anisotropic filtering, the sigma vector (%i) must match image dimensions (%i)" %( len(aParDict['sigma']),data1.ndim)  ,'warning')

    # -- 1st iteration:
    aLogStr='MPff_gauss: sigma='+str(aParDict['sigma'])
    data2=scipy.ndimage.filters.gaussian_filter(data1,aParDict['sigma'],order=aParDict['order'])
    Plib_log.logMsg(fLogger,aLogStr+" 1.pass." ,'info')
    # -- more iterations:
    # for efficiency we recycle the data1 array from above and swap back and forth:
    for kk in range(aParDict['reps']-1):
        scipy.ndimage.filters.gaussian_filter(data2,aParDict['sigma'],output=data1,order=aParDict['order'])
        aBuf=data2; data2=data1; data1=aBuf; aBuf=[]
        Plib_log.logMsg(fLogger,aLogStr+" %i.pass." %(kk+2 ),'info')

    return data2

# =============================================================
# =============================================================
def MPff_inorm(data1, aFilterArgString,**keywords):
    """normalize intensity to given range min-max
        'min=0'   lower end of range (default=actual min)
        'max=1'   upper end of range (default=actual max)
    """
    # . Args: min=1 , max=100 or range= '1-100'
    # if min or max is not specified, the current data min/max is used
    # NOTE that integer arrays will be cast to float32

    fLogger=None
    aDataOut=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']

    # --- cast to float
    if not (np.issubdtype(data1.dtype, np.float32) or np.issubdtype(data1.dtype, np.float64)):
        Plib_log.logMsg(fLogger,"data array is int. Will cast to float32." ,'info')
        data1=data1.astype(np.float32,copy=False)
    
    aMax=np.max(data1)
    aMin=np.min(data1)

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'min':(-np.inf,np.inf,aMin), 'max':(-np.inf,np.inf,aMax) }
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    aScale=(aParDict['max']-aParDict['min'])/(aMax-aMin)
    #  try to do all operations in-place:
    data1-=aMin
    np.multiply(data1,aScale,out=data1)
    data1+=aParDict['min']
    Plib_log.logMsg(fLogger,"normalize from range %.5f-%.5f to new range %.5f-%.5f" %(aMin,aMax, np.min(data1),np.max(data1)),'info')
  
    return data1

# =============================================================
# =============================================================
def MPff_invert(data1, aFilterArgString,**keywords):
    """invert image, relative to max=X, i.e. return X-image, default max=1
        'max=1'   pivot value to invert at
    """

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    
    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'max': (-np.inf,np.inf,1)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    data1=aParDict['max']-data1
    aLogStr="max=%.f , NZC=%i" %( aParDict['max'], np.count_nonzero(data1))
    Plib_log.logMsg(fLogger,aLogStr,'info')

    return data1

# =============================================================
# =============================================================
def MPff_island(data1, aFilterArgString,**keywords):
    """island removal. same as MPff_connect
        'keeplabels=0': set to 1 to keep connectivity labels, otherwise data>0 is returned
        'individuallabels=0':  set to 1 to process separately for each label present, 0 to process once
                                for all labels
     """

    aKPar={'log': None , # logger object

          }
    if keywords:
        for xx in keywords: aKPar[xx]=keywords[xx]

    fArgTemplate={ 'keeplabels': (0,1,0), 'individuallabels': (0,1,0),}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=aKPar['log'])
    if aParDict['individuallabels']:
        aLabelsPresent=np.unique(data1)
        aLabelsPresent=aLabelsPresent[aLabelsPresent>0]
        Plib_log.logMsg(aKPar['log'], "individuallabels is set: running connectivity on each label: %i runs" %(len(aLabelsPresent)) ,'info')
        data2=np.zeros(data1.shape)
        aMaxLabel=0
        for xx in aLabelsPresent:
            aBuf = MPff_connect(data1==xx, aFilterArgString, **keywords)
            aBufObjCount = np.max(aBuf)
            Plib_log.logMsg(aKPar['log'], "connectivity on label %i: %i objects" %(xx,aBufObjCount ) ,'info')
            if aParDict['keeplabels']:
                aBuf[aBuf>0]=aBuf[aBuf>0]+aMaxLabel
                aMaxLabel += aBufObjCount
                data2[aBuf>0]=aBuf[aBuf>0]
                Plib_log.logMsg(aKPar['log'], "keeping obj.label current count at %i" %(aMaxLabel ) ,'info')
            else: data2[aBuf>0]=xx # keep orig label
    else:
        data2= MPff_connect(data1, aFilterArgString,**keywords)
    # connectivity yields indiv object labels. Unless requested, we threshold back to binary:
    if aParDict['keeplabels']<1 and aParDict['individuallabels']<1 :
        data2=np.multiply(data1,data2>0)
    return data2

# =============================================================
# =============================================================
def MPff_islandsplit2(data1, aFilterArgString,**keywords):
    """split labelmap with objects into smaller pieces RECURSIVE VERSION
        Note this expects data1 to have a connectivity applied, i.e. we expect objects to have distinct labels
        
        'minsize=0':  minimal island size, islands below this threshold are removed (0)
        'openkernel=3': kernel for opening to separate (3)
        'openreps=1': repeats for morph.opening to separate islands (1)
        'open2d=0':  flag & axis direction for 2D-opening (0)
        'splitsize=100':  min. size threshold for islands to include in separation (100)
        'maxiter=100': max.iteration limit for assigning boundary voxels. (100)
        'ctype=2': connectivity type (used only when keyword crun=True)
        'cdim=3': connectivity dimension (used only when keyword crun=True)
        
        function keywords: islandStats=True: returns object sizes & other stats, crun=True : rerun connectivity
     """

    import scipy.ndimage

    # if called from a FilterSeries, parameters are passed via an aFilterArgString exclusively. If called outside the filter context, keywords are used.
    # note that all the args from aFilterArgString are translated to keywords below.
    fArgTemplate={ 'splitsize': (12,np.inf,100), 'maxiter': (1,3000,100),'open2d':(0,1,0), 'openreps':(1,100,1),'openkernel':(2,100,3), 'minsize':(0,np.inf,0),'ctype':(1,3,2),'cdim':(1,3,3),'upsample': (1,100,1),'crun':(0,1,1) }
   
    aKPar={'log': None,  # logger object
           'verbose': False, # verbose flag
           'islandStats': None,# returns object sizes & other stats
           'crun':False, # option to rerun the connectivity labeling
           }

    # the logger is the one keyword we need immediately (passed on to ParseArgString below):
    if keywords and 'log' in keywords: aKPar['log']=keywords['log']
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=aKPar['log'])

    #  to share outside the filter context, we allow setting all parameters via keywords. But the defaults still are taken from fArgTemplate above, so we have to first replace here with the defaults and then overwrite with user settings:


    for xx in aParDict: aKPar[xx]=aParDict[xx]

    if keywords:
        for xx in keywords: aKPar[xx]=keywords[xx]
    
    # aRes will hold the collected object stats, which are returned to the caller upon request (aKPar['islandStats'])
    aRes={}

    #  --- run connectivity
    if aKPar['crun']:
        aStructure=scipy.ndimage.generate_binary_structure(aKPar['cdim'],aKPar['ctype'] )
        data2=np.zeros(data1.shape,dtype=np.uint16)
        nb_labels = scipy.ndimage.label(data1,aStructure,output=data2)
        #aObjectSizes = scipy.ndimage.sum(data1, data2, range(nb_labels + 1))
        Plib_log.logMsg(aKPar['log'], "running initial connectivity (%sd,type=%i)" %(aKPar['cdim'],aKPar['ctype']) ,'info')
    else: data2 = data1

    return SingleIslandSplitIterative(data2,**aKPar)


# =============================================================
# =============================================================
def MPff_islandsplit(data1, aFilterArgString,**keywords):
    """split labelmap with objects into smaller pieces
        Note this expects data1 to have a connectivity applied, i.e. we expect objects to have distinct labels
        
        'minsize=0':  minimal island size, islands below this threshold are removed (0)
        'openkernel=3': kernel for opening to separate (3)
        'openreps=1': repeats for morph.opening to separate islands (1)
        'open2d=0':  flag & axis direction for 2D-opening (0)
        'splitsize=100':  min. size threshold for islands to include in separation (100)
        'maxiter=100': max.iteration limit for assigning boundary voxels. (100)
        'ctype=2': connectivity type (used only when keyword crun=True)
        'cdim=3': connectivity dimension (used only when keyword crun=True)
        
        function keywords: islandStats=True: returns object sizes & other stats, crun=True : rerun connectivity
     """
    import scipy.ndimage

    # if called from a FilterSeries, parameters are passed via an aFilterArgString exclusively. If called outside the filter context, keywords are used.
    # note that all the args from aFilterArgString are translated to keywords below.
    fArgTemplate={ 'splitsize': (12,np.inf,100), 'maxiter': (1,3000,100),'open2d':(0,3,0), 'openreps':(1,100,1),'openkernel':(2,100,3), 'minsize':(0,np.inf,0),'ctype':(1,3,2),'cdim':(1,3,3),'upsample': (1,100,1),'crun':(0,1,1),'dynopen':(0,1,0) }
   
    aKPar={'log': None,  # logger object
           'verbose': False, # verbose flag
           'islandStats': None,# returns object sizes & other stats
           'crun':False, # option to rerun the connectivity labeling
           }

    # the logger is the one keyword we need immediately (passed on to ParseArgString below):
    if keywords and 'log' in keywords: aKPar['log']=keywords['log']
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=aKPar['log'])

    #  to share outside the filter context, we allow setting all parameters via keywords. But the defaults still are taken from fArgTemplate above, so we have to first replace here with the defaults and then overwrite with user settings:


    for xx in aParDict: aKPar[xx]=aParDict[xx]

    if keywords:
        for xx in keywords: aKPar[xx]=keywords[xx]
    
    # aRes will hold the collected object stats, which are returned to the caller upon request (aKPar['islandStats'])
    aRes={}

    #  --- run connectivity
    if aKPar['crun']:
        aStructure=scipy.ndimage.generate_binary_structure(aKPar['cdim'],aKPar['ctype'] )
        data2=np.zeros(data1.shape).astype(np.uint16)
        nb_labels = scipy.ndimage.label(data1,aStructure,output=data2)
        #aObjectSizes = scipy.ndimage.sum(data1, data2, range(nb_labels + 1))
        Plib_log.logMsg(aKPar['log'], "running initial connectivity (%sd,type=%i)" %(aKPar['cdim'],aKPar['ctype']) ,'info')
    else: data2 = np.copy(data1).astype(np.uint16)

    aLblBuf= np.unique(data2)
    aRes['objnum'] = len(aLblBuf)-1 # not counting zero
    aRes['objsizes'] = np.array(scipy.ndimage.sum(data2>0, data2, list(range(aRes['objnum']+1))))
    # for some datatypes ndimage.sum seems to return a regular list, which below will cause trouble for  aSizeMask = aRes['objsizes'] < aParDict['minsize']. Hence we cast to np.array
    Plib_log.logMsg(aKPar['log'], "found %i objects with size %.2f +/- %.2f" %(aRes['objnum'],np.mean(aRes['objsizes']), np.std(aRes['objsizes'])),'info')
    if not any(aRes['objsizes']>0):
        Plib_log.logMsg(aKPar['log'], "no valid objects found. returning." ,'warning')
        return data1
    
    # a size filter can be done using scipy.ndimage.labeled_comprehension(input, labels, index, func, out_dtype, default, pass_positions=False)[source], which applies a function to each label. In this case the function would delete the ROI based on size. In this case input and labels would be the same image, index would be the list of labels to process or None to merge all non-zero labels into a single call
    if aParDict['minsize']>0:
        # calculate sizes via the label option:
        aSizeMask = np.less(aRes['objsizes'] , aParDict['minsize'])
        aRemoveMask = aSizeMask[data2.astype(np.int16)]
        data2[aRemoveMask] = 0
        # this will give me a pixel count of objects KEPT:
        aRes['pixkept']=np.count_nonzero(data2)
        aRes['pixremoved']=sum(aRes['objsizes'])-aRes['pixkept']
        # and this will yield an object count of objects KEPT
        aRes['objkept']=len(set(data2[~aRemoveMask]))
        #aHist=scipy.ndimage.measurements.histogram(data2, 1, nb_labels, nb_labels, labels=data2)
        # if we removed islands we now have a discontinuous label range
        aLblRemoved=np.where(aSizeMask)[0]
        # relabel:
        aRes['objnum'] = scipy.ndimage.label(data2,aStructure,output=data2)
        aRes['objsizes'] = scipy.ndimage.sum(data2>0, data2, list(range(aRes['objnum']+1)))
        aRes['objremoved']=len(aLblRemoved)
        Plib_log.logMsg(aKPar['log'],"min.size criterion: removed %i objects smaller than %i voxels (%i voxels total). Keeping %i objects." %(aRes['objremoved'],aParDict['minsize'],aRes['pixremoved'],aRes['objnum']) ,'info')

    # first obj. (index 0) is the background. Note that after this the image labels will be the object size index+1 !
    aRes['objsizes']=aRes['objsizes'][1:]

    # ---- SPLIT ojects
    aOldNum=aRes['objnum']
    #Plib_log.logMsg(aKPar['log'],"MPlib_Image.Islands separation: Opening with %ix%i cross kernel" %(aParDict['openkernel'],aParDict['openkernel']  ) ,'info')

    # because of the above offset/removal of the background label from the 'objsizes' list, the indices are offset to the image labels, i.e. the image labels will be the object size index+1 :
    aLargeObjectOrigLabel=1+np.argwhere(aRes['objsizes']>=aParDict['splitsize']) # labels of objects > aParDict['splitsize']
    # build binary mask with only the large objects:
    aVol_LargeObjectsMask=np.zeros(data2.shape, dtype=np.int16)
    # this yields the enclosing box for each separate label:
    aObjBoxes=scipy.ndimage.find_objects(data2)
    # objects smaller than aParDict['splitsize'] need not be processed, since after opening there would be nothing left. aObjBoxes is in the order of labels, so the sizes match up with aRes['objsizes'][ii]
    if all(aRes['objsizes']<aParDict['splitsize']):
        Plib_log.logMsg(aKPar['log'], "no valid objects found. returning." ,'info')
        return data1
    aiObjectsToSplit=np.argwhere(aRes['objsizes']>=aParDict['splitsize']).flatten()
    Plib_log.logMsg(aKPar['log'],"%i large objects (>%i) out of %i, for splitting " %(len(aiObjectsToSplit),aParDict['splitsize'],aRes['objnum'] ),'info')    
 
    aMaxLabel=aRes['objnum']+1 # new labels start here
    aVol_NewLabelsAll=np.copy(data2)
    aActualSplitCount=0
    # aObjStats[0] holds stats before, [1] after splitting:
    aObjStats=[(np.mean(aRes['objsizes'][aiObjectsToSplit]),
                np.std(aRes['objsizes'][aiObjectsToSplit]) ,
                np.min(aRes['objsizes'][aiObjectsToSplit]) ,
                np.max(aRes['objsizes'][aiObjectsToSplit]) )
                ]

    for ii in aiObjectsToSplit: # enumerate(aObjBoxes):

        aBuf=data2[aObjBoxes[ii]]
        aSingleObjectSplit=SingleIslandSplit(aBuf==ii+1,
                            newLabelOffset=aMaxLabel,**aKPar)
        aNewMaxLabel=np.max(aSingleObjectSplit)
        if aNewMaxLabel>(aMaxLabel+1):
            # if the object was split, we clear the object size entry to track obsolete labels:
            aRes['objsizes'][ii]=0
            aMaxLabel=aNewMaxLabel
            # we can't replace the entire box, since it likely contains other labels, we only replace label ii+1
            # rejoin the original unaffected labels:
            aVol_NewLabelsAll[aObjBoxes[ii]]=aSingleObjectSplit+aBuf*(aBuf!=ii+1)
            aActualSplitCount+=1

    aMergeLabels=np.unique(aVol_NewLabelsAll)[1:]
    aMergeSizes=np.array([np.count_nonzero(aVol_NewLabelsAll==xx) for xx in aMergeLabels])
    data2=aVol_NewLabelsAll
    if len(aiObjectsToSplit)>0:
        aObjStats.append((np.mean(aMergeSizes),
                    np.std(aMergeSizes ),
                    np.min(aMergeSizes),
                    np.max(aMergeSizes)))
                   
        Plib_log.logMsg(aKPar['log'],"separation complete: split %i of %i candidate (>%i) objects (%.1f%%). From %i to %i objects." %(aActualSplitCount,len(aiObjectsToSplit),aParDict['splitsize'],100.0*float(aActualSplitCount)/len(aiObjectsToSplit),aRes['objnum'],len(aMergeLabels)) ,'info')
    else: Plib_log.logMsg(aKPar['log'],"separation complete: no objects found for splitting.",'info')
    aRes['objnum']=len(aMergeLabels)


    # sort in descending order of object size:
    aSortAi=np.argsort(aMergeSizes) # indices of array sorted
    aSortAi=aSortAi[::-1] # we want descending sort order
    # object sizes in descending order: aMergeSizes[aSortAi]
    # labels of objects in descending order: aMergeLabels[aSortAi]
    aRes['objsizes']=aMergeSizes[aSortAi] # we want descending sort order

    Plib_log.logMsg(aKPar['log'],"sorting by object size. Largest object (%i voxels) = label 1. Smallest (%i voxels) = label %i" %(aRes['objsizes'][0],aRes['objsizes'][-1],len(aRes['objsizes']) ) ,'info')
    aLblBuf=np.zeros(data2.shape, dtype=np.int16)
    for ii,xx in enumerate(aSortAi): aLblBuf[data2==aMergeLabels[xx]]=ii+1


    if aKPar['islandStats'] :
        # we expect aKPar['islandStats'] to be a dictionary passed by the caller where the result statistics are stored. So we copy aRes fields into it (not replace)
        for xx in aRes: aKPar['islandStats'][xx]=copy.deepcopy(aRes[xx])

    return aLblBuf



# =============================================================
# =============================================================
def MPff_itkAnisotropicDiffusion(data1, aFilterArgString,**keywords):
    """itk 3D filter.
         'sigma=1.0'   stdev. of Gauss function (default =1.0)
         'reps=1'      number of repetitions (default=1)
         'order=0'     (optional) derivative order.  1st or 2nd derivative of Gaussian
        """

    # itk filter lib. Args: reps=2, sigma=1.2 (Gaussian stdev ), order=0
    # NOTE: if data1 is of type int, it will be cast to float32
    # order=1,2 will use 1st or 2nd derivative Gaussian
    # details on: https://docs.scipy.org/doc/scipy-0.16.1/reference/generated/scipy.ndimage.filters.gaussian_filter.html

    import SimpleITK as sitk

    fLogger=None
    fHeader=None
    if keywords:
        if 'log' in keywords: fLogger = keywords['log']
        if 'header' in keywords: fHeader = keywords['header']

    # --- convert & verify args, type and range (min,max,default):
    # default timestep of 0.0625 is tailored to resolution of 256: 256*0.0625 = 16
    fArgTemplate={ 'timestep': (0,1,0.0625), 'conductance':(0.0,100.0,1.0), 'iterations':(0,100,1), 'condupdate': (1,100,1)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    # if sigma is a list>1, we expect 3 values for anisotropic gauss filtering

    # --- cast to float
    if not ( np.issubdtype(data1.dtype ,np.float32) or  np.issubdtype(data1.dtype ,np.float64) ):
        Plib_log.logMsg(fLogger,"data array is int. Will cast to float32." ,'warning')
        data1=data1.astype(np.float32,copy=False)

    # --- create itk image
    aITKimage=sitk.GetImageFromArray(data1)
    # aITKimage = sitk.Image(data1.shape, sitk.sitkInt8)
    if fHeader:
        aITKimage.SetSpacing(fHeader['pixdim'][1:4])
        aITKimage.SetOrigin([ fHeader['qoffset_x'],fHeader['qoffset_y'],fHeader['qoffset_z']])
        aOrientation = np.array([fHeader['srow_x'][:3], fHeader['srow_y'][:3], fHeader['srow_z'][:3]])
        # ITK uses LPS , and Nifti uses RAS:
        ras2lps = np.array([[-1.0/fHeader['pixdim'][1], 0, 0], [0, -1.0/fHeader['pixdim'][2], 0], [0, 0, 1.0/fHeader['pixdim'][3]]])
        aITKimage.SetDirection(np.multiply(ras2lps,aOrientation))

    # ----------- set parameters
    aLogStr='AnisotropicDiffusionFilter: '
    for xx in aParDict: aLogStr+='%s=%.4f' %(xx,aParDict[xx])
    Plib_log.logMsg(aKPar['log'], aLogStr, 'info')

    corrector = sitk.GradientAnisotropicDiffusionImageFilter()
    #corrector = sitk.CurvatureAnisotropicDiffusionImageFilter()

    aRes=corrector.Execute(aRefImg, aParDict['timestep'], aParDict['conductance'], aParDict['condupdate'],  aParDict['iterations'])
    data2 = sitk.GetArrayFromImage(aRes)

    return data2

# =============================================================
# =============================================================
def MPff_label(data1, aFilterArgString,**keywords):
    """keep or remove indiv. labels or label range
        'include=()' labels to keep
        'exclude=()' labels to remove
        Examples:
        'include=2-30,exclude=4-6: would keep labels between 2 and 30, but not labels between 4 and 6, i.e. (2,3,7,8,9,...30).
        Just 'include=(4,5)' will only keep labels 4 & 5 and set all else to 0.
        Just 'exclude=(10,18)' will only remove labels 10 and 18 and keep everything else.
        NOTE that exclusion is applied AFTER inclusion (see first example), so 'exclude=1-100,include=5 will NOT keep label 5. """

    fLogger=None

    if keywords:
        if 'log' in keywords: fLogger=keywords['log']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'include':(-np.inf,np.inf,[]),'exclude':(-np.inf,np.inf,[]) }
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    if len(aParDict['include'])<1: aMask=np.ones(data1.shape).astype(np.bool)
    else: aMask=ROIBuild (data1, aParDict['include'])

    aExcludeMask=ROIBuild (data1, aParDict['exclude'])
    aMask[aExcludeMask]=0

    aLabelsOrig=np.unique(data1)
    data1[~aMask]=0
    aLabelsKept=np.unique(data1)

    aLogStr='kept %i of %i labels (incl. 0). NZC=%i' %(len(aLabelsKept),len(aLabelsOrig),np.count_nonzero(data1))
    if len(aLabelsKept)<10: aLogStr += ", labels=%s"%str(aLabelsKept)
    Plib_log.logMsg(fLogger,aLogStr,'info')
    return data1

# =============================================================
# =============================================================
def MPff_laplace(data1, aFilterArgString,**keywords):
    """Multidimensional Laplace filter using gaussian second derivatives
    'sigma=0.6'  stdev of Gaussian
    """

    import scipy.ndimage
    
    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'sigma':(0,np.inf,0.6) }
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    data2=scipy.ndimage.filters.gaussian_laplace(data1,aParDict['sigma'])
    return data2
# =============================================================
# =============================================================
def MPff_median(data1, aFilterArgString,**keywords):
    """median filter, based on scipy.ndimage.median_filer.
        'kernel=3'  size of 3D kernel (3),
        'reps=1'    number of repetitions (1)
    """
    import scipy.ndimage
    
    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'kernel':(0,300,3) ,'reps':(0,100,1)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    # -- 1st iteration:
    data2=scipy.ndimage.filters.median_filter(data1,size=aParDict['kernel'])
    
    # -- more iterations:
    # for efficiency we recycle the data1 array from above and swap back and forth:
    for kk in range(aParDict['reps']-1):
        scipy.ndimage.filters.median_filter(data2,size=aParDict['kernel'],output=data1)
        aBuf=data2; data2=data1; data1=aBuf; aBuf=[]

    return data2



# =============================================================
# =============================================================
def MPff_morph(data1, aFilterArgString,**keywords):
    """generic 3D morphological filter. wrapper for:
        dilation, erosion, closing, opening.
        Note: graylevel by default. For binary, set binary=1
        
        'kernel=3'  kernel size in voxels
        'reps=1'    repetitions of the filter, i.e. apply multiple times
        'binary=0'  run binary versions (vs. grayscale)
        '2d=0'      use 2D kernel (0=use3D, 1=axial, 2=sag, 3=cor)
        'diff=0'    subtract original at the end (1=res-orig, 2=orig-res)
        'lock=()'   (optional) prevent changes to these labels
        'unlock=()' (optional) prevent changes to all except these labels
        'target (optional) only apply to specific label
     """
    import scipy.ndimage
    
    fLogger=None

    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'header' in keywords: fHeader=keywords['header']
                

    # --- convert & verify args, type and range (min,max,default):
    # kernel: kernel size in voxels
    # reps: repetitions of the filter, i.e. apply multiple times
    # binary: run binary versions (vs. grayscale)
    # 2D: use 2D kernel (0=use3D, 1=axial, 2=sag, 3=cor)
    # diff: subtract original at the end (1=res-orig, 2=orig-res)
    # lock: prevent changes to these labels
    # unlock: prevent changes to all except these labels
    
    fArgTemplate={ 'kernel': (0,100,3),'reps':(0,500,1),'binary':(0,1,0),'2d':(0,3,0),'diff':(0,2,0),
                   'target': (-np.inf,np.inf,[]) ,'lock': (-np.inf,np.inf,[]),'unlock': (-np.inf,np.inf,[])}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)


    aFnLUT={
        'MPff_dilate': (scipy.ndimage.grey_dilation,scipy.ndimage.binary_dilation),
        'MPff_erode': (scipy.ndimage.grey_erosion,scipy.ndimage.binary_erosion),
        'MPff_open': (scipy.ndimage.grey_opening,scipy.ndimage.binary_opening),
        'MPff_close': (scipy.ndimage.grey_closing,scipy.ndimage.binary_closing)
    }

    if aParDict['name'] not in aFnLUT:
        Plib_log.logMsg(fLogger,"function not recognized:%s. ignoring filter step",'warning')
        return data1
    aFnObj=aFnLUT[aParDict['name']][aParDict['binary']]
    Plib_log.logMsg(fLogger,"function = %s" %str(aFnObj) ,'info')

    
    aFKernel=KernelBuild(aParDict['kernel'],K2D=aParDict['2d']) # ,log=fLogger
    #aFKernel=scipy.ndimage.generate_binary_structure(3, 1)
    #aFKernel=scipy.ndimage.iterate_structure(aFKernel,aParDict['kernel']/2)
    aLogStr=""
    data2=np.copy(data1) # use copy instead of zeros, so that iterations=0 will return original
    data00=np.copy(data1) #  another copy for final comparison (change count)
    if aParDict['diff']>0 or aParDict['diff'] or aParDict['lock'] or aParDict['unlock'] or aParDict['target'] : aOrigBuf=np.copy(data1)
    
    if aParDict['lock']:
        aFillIntoMask=~ROIBuild(data1,aParDict['lock'])
        Plib_log.logMsg(fLogger, 'lock: fill into mask = %i voxels' %np.count_nonzero(aFillIntoMask), 'info')

    if aParDict['unlock']:
        aFillIntoMask=ROIBuild(data1,aParDict['unlock'])
        Plib_log.logMsg(fLogger, 'unlock: fill into mask = %i voxels' % np.count_nonzero(aFillIntoMask), 'info')

    if aParDict['target']:
        aTargetBuf=ROIBuild(data1,aParDict['target'],keeplabels=True)
        data1=np.copy(aTargetBuf) # still need aTargetBuf to determine what changed
        Plib_log.logMsg(fLogger, 'target:  %i voxels' % np.count_nonzero(aTargetBuf), 'info')

    '''# -- debug save masks
    import nibabel as nib
    import MPlib_FileIO
    aInterMedImg = nib.Nifti1Image(aFillIntoMask, None, header=fHeader)
    MPlib_FileIO.writeNifti(aInterMedImg, '__fillIntoMask.nii.gz')
    aInterMedImg = nib.Nifti1Image(aTargetBuf, None, header=fHeader)
    MPlib_FileIO.writeNifti(aInterMedImg, '__aTargetBuf.nii.gz')
    '''



    if aParDict['binary']:
        aLogStr+='binary '
        aFnObj(data1,structure=aFKernel,iterations=aParDict['reps'],output=data2)
    else:
        aLogStr+='graylevel '
        for mm in range(aParDict['reps']):
            if mm>0: aBuf=data2; data2=data1; data1=aBuf; aBuf=[]
            aFnObj(data1,footprint=aFKernel,output=data2,mode='constant', cval=0)

    if aParDict['target']:
        # we keep only the parts where data2 now differs:
        aXferMask=data2!=aTargetBuf # labels to xfer
        data2[~aXferMask] = aOrigBuf[~aXferMask];

    if aParDict['lock'] or aParDict['unlock']:
        # only changes of these labels are allowed
        data2[~aFillIntoMask]=aOrigBuf[~aFillIntoMask]

    aChangeCount=np.count_nonzero(data2!=data00)
    aLogStr+=aParDict['name'].replace('MPff_','')+" size %i, %i passes. NZC=%i, changed=%i" %( aParDict['kernel'], aParDict['reps'],np.count_nonzero(data2),aChangeCount)
    Plib_log.logMsg(fLogger,aLogStr,'info')
    # Note: numpy subract function was deprecated for datatype boolean
    # we cast to int. Note that this implies a datatype change if a diff option is selected.
    if aParDict['diff']==1: return np.subtract(data2,aOrigBuf,dtype=np.int)
    if aParDict['diff']==2: return np.subtract(aOrigBuf,data2,dtype=np.int)

    return data2


# =============================================================
# =============================================================
def MPff_offset(data1, aFilterArgString,**keywords):
    """offset non-zero image intensities with a scalar increment
    'offset=100.0' value to offset intensities with, i.e. all values>0 will be +100
    Note: converts to float if offset is non-int
    """

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'offset': (-np.inf,np.inf,0)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    # --- cast to float
    if (aParDict['offset']-np.floor(aParDict['offset']))>0 and (not (np.issubdtype(data1.dtype, np.float32) or np.issubdtype(data1.dtype, np.float64))):
        Plib_log.logMsg(fLogger,"MPff_offset: data array is not float. Will cast to float32." ,'info')
        data1=data1.astype(np.float32,copy=False)
    data1[data1>0]=data1[data1>0]+aParDict['offset']
    Plib_log.logMsg(fLogger,"offset by %f. New range = %f - %f" %(aParDict['offset'], np.min(data1), np.max(data1)),'info')

    return data1

# =============================================================
# =============================================================
def MPff_objmajori(data1, aFilterArgString,**keywords):
    """apply a majority-label rule to connected objects, i.e. all connected objects will have the same label as the majority within that object.
       aFilterArgString:
            'connectivity=2' type of connectivity kernel (as used by scipy.ndimage.label)
            'connectivity=3' yields a full 3x3x3 cube (all diagonals), 27 voxels total
            'connectivity=2' yields a full 3x3x3 cube minus the 8 corners, 19 voxels total
            'connectivity=1' yields a 3D cross, i.e. a 2D cross with 1 center vox each in adjacent planes, i.e. 7 voxels total (4-neighbors
            'minsize=0: optional size filter. objects smaller than minsize are skipped
            'target=1': target label, i.e. only this label is changed
            'fullobj=0': flag to ignore target label and apply majority rule to all voxels of an object

        keywords:
            objImg: provide external image to use for object def. (instead of connectivity on data1)
    """
    from scipy import stats,ndimage

    fLogger=None
    fObjImg=None  # external object image (instead of connectivity)

    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'objImg' in keywords: fObjImg=keywords['objImg']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'connectivity':(1,3,2) ,'target':(-np.inf,np.inf,1),'minsize':(0,np.inf,1),'maxsize':(0,np.inf,np.inf),'fullobj':(0,1,0)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    aDimensions=3

    if data1.dtype == np.float32 or data1.dtype == np.float64:
        Plib_log.logMsg(fLogger, "input data is float. rounding and casting to int16" , 'info')
        data1=np.round(data1).astype(np.int16)

    # --- if used, build a mask for all target label voxels
    if aParDict['fullobj']<1: aTargetMask=data1==aParDict['target']
    else: aTargetMask=None

    if fObjImg:
        Plib_log.logMsg(fLogger, "using external image for object definition", 'info')
        data2 = fObjImg
        ai=np.unique(data2)
        if ai[0]==0: ai=ai[1:]
        if not all(data2.shape==data1.shape):
            Plib_log.logMsg(fLogger, "external image dimensions (%s) do not match main image (%s). Cannot process. returning original" %(str(data2.shape), str(data1.shape)), 'warning')
            return data1
    else:
        aStructure = ndimage.generate_binary_structure(aDimensions, aParDict['connectivity'])
        data2,nb_labels = ndimage.label(data1>0, aStructure)
        ai=list(range(1,nb_labels + 1))

    aObjectSizes = ndimage.sum(data2>0,data2, index=ai)

    if aObjectSizes.size > 0:
        Plib_log.logMsg(fLogger,
                         "found %i objects with size stats (mean,stdev,median,max) = (%.2f, %.2f,%.2f,%.2f )" % (
                          nb_labels, np.mean(aObjectSizes), np.std(aObjectSizes),
                         np.median(aObjectSizes), np.max(aObjectSizes)), 'info')

    aRelabelCount=0 # counts objects set entirely to target label
    aRestoreCount=0 # counts objects where target label is removed

    for kk in range(1,nb_labels+1):
        aMBuf=data2==kk
        aObjSize=np.count_nonzero(aMBuf)
        if aObjSize>aParDict['maxsize']:
            Plib_log.logMsg(fLogger, "  object %i. size %i is above size limit (%i). Skipping." % (
            kk , aObjSize, aParDict['maxsize']), 'info')
            continue

        if aTargetMask is None:
            # no specific target label, we simply replace with the mode:
            aAllLabels = np.unique(data1[aMBuf])
            if len(aAllLabels)>1:
                aMode = stats.mode(data1[aMBuf])[0]
                data1[aMBuf] = aMode
                Plib_log.logMsg(fLogger, "   object %i. size %i with %i labels. setting all to label %i" %(kk,aObjSize,len(aAllLabels), aMode), 'info')
                aRelabelCount += 1
        else:
            aMBTarget=np.logical_and(aMBuf, aTargetMask ) # the object voxels that have the target label
            aMBRef = np.logical_and(aMBuf, ~aTargetMask )  # the object voxels that do NOT have the target label
            aLblCount=np.count_nonzero(aMBTarget )

            if aLblCount<1 or aLblCount==aObjSize: continue # no mixed labels
            aVolFraction=float(aLblCount)/aObjSize
            Plib_log.logMsg(fLogger, "   object %i. size %i of which %i are label %i , fract=%.3f" %(kk,aObjSize,aLblCount, aParDict['target'], aVolFraction), 'info')

            if aVolFraction>aParDict['minsize']:
                data1[aMBuf] = aParDict['target']
                aRelabelCount+=1
            else:
                # the new label is the mode of the remaining labels
                try: aMode = stats.mode(data1[aMBRef])[0]
                except:
                    aOtherLabels = list(set(np.unique(data1[aMBuf])) - set([aParDict['target']]))
                    Plib_log.logMsg(fLogger, "   could not obtain mode of other labels (%s) within object. skipped." %(str(aOtherLabels)), 'warning')
                else:
                    aRestoreCount += 1
                    data1[aMBTarget]=aMode

    if aTargetMask is None:
        Plib_log.logMsg(fLogger, 'relabeled %i mixed of total %i objects' % (aRelabelCount,nb_labels ), 'info')
    else:
        Plib_log.logMsg(fLogger, 'relabeled %i mixed objects entirely to target label %i' % (aRelabelCount, aParDict['target']), 'info')
        Plib_log.logMsg(fLogger, '%i mixed objects where target label %i was removed' % (aRestoreCount, aParDict['target']), 'info')

    return data1
# =============================================================
# =============================================================
def MPff_fixoffsetpair(data1, aFilterArgString,**keywords):
    """relabel pairs of labels with a specific offset, e.g. label 28 and label 1028 (offset=1000) the rationale being only one of the two
       labels should exist.
       'offset' : label offset that defines a pair, e.g. offset=1000 defines a pair of label X,X+1000, default = 1000
       'thresh' : size threshold as fraction of larger object (<1) or as absolute voxel count , default = 0.1
       'sizemin' : min. size threshold as fraction of larger object (<1) or as absolute voxel count , default = 0
       'sizemax' : max. size threshold as fraction of larger object (<1) or as absolute voxel count , default = np.inf
       'dir' : directonal constraint, only relabel by adding or removing offset, respectively
       Examples:
        'offset=1000, sizemax=0.1' relabel if smaller object is <=10% of the larger one, relabel in either direction
        'offset=1000, sizemax=10' relabel if smaller object is <=10 voxels in size
        'offset=1000, sizemax=0.1, dir=1  ' only relabel in the direction of the offset, e.g.  28 -> 1028
        'offset=1000, sizemax=0.1, dir=-1 ' only relabel in the direction opposite to the offset, e.g. 1028 -> 28

        Note: only labels where there is a pair (e.g. 28,1028) will be processed, labels without a matching offset will be ignored

    """

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'offset':(1,np.inf,1000) ,'sizemin':(0.0,np.inf,0.0),'sizemax':(0.0,np.inf,np.inf),'dir':(-1,1,0)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    # --- find label pairs
    # by definition an offset is only unambiguous for labels < offset, so the max. label to check will be offset-1:
    aLabels=np.unique(data1)
    # only labels greater than the offset could be part of a pair:
    aOffsetLabels=aLabels-aParDict['offset']
    aOffsetLabels=aOffsetLabels[aOffsetLabels>0]
    aSetOfPairs=np.intersect1d(aLabels,aOffsetLabels)

    Plib_log.logMsg(fLogger, '%i labels pairs found for offset %i' % (len(aSetOfPairs), aParDict['offset']), 'info')
    aRelabelCount=0
    aVoxCount=0
    for xx in aSetOfPairs:
        aVol1=np.count_nonzero(data1==xx)
        aVol2=np.count_nonzero(data1 == xx+aParDict['offset'])
        # we define aPair as relabel from left to right, i.e. elemen [1] is the reference and element [0] is relabeled
        # if dir==0 then the reference is the larger one
        aPair= [ (xx,aVol1), (xx+aParDict['offset'],aVol2)  ]
        if aParDict['dir']>0: pass
        if aParDict['dir']<0: aPair= aPair[::-1] # flip order
        if aParDict['dir']==0:
            ai=np.argsort([aVol1,aVol2])
            aPair=[ aPair[ai[0]],aPair[ai[1]]]

        if aParDict['sizemin']<1.0: aMinSizeCriterion = aPair[0][1] >= aParDict['sizemin']*aPair[1][1]
        else: aMinSizeCriterion = aPair[0][1] >= aParDict['sizemin']
        if aParDict['sizemax']<1.0: aMaxSizeCriterion = aPair[0][1] <= aParDict['sizemax']*aPair[1][1]
        else: aMaxSizeCriterion = aPair[0][1] <= aParDict['sizemax']
        aSizeCriterion=aMinSizeCriterion and aMaxSizeCriterion
        Plib_log.logMsg(fLogger, "label pair %s: size criterion %s & %s = %s " % (str(aPair),aMinSizeCriterion,aMaxSizeCriterion,aSizeCriterion), 'info')
        if aSizeCriterion:
            Plib_log.logMsg(fLogger, "relabel %i -> %i (%i voxels) " % (aPair[0][0],aPair[1][0],aPair[0][1]), 'info')
            data1[data1==aPair[0][0]]=aPair[1][0]
            aRelabelCount+=1
            aVoxCount+=aPair[0][1]

    Plib_log.logMsg(fLogger, 'relabeled %i labels; %i voxels total' % (aRelabelCount, aVoxCount), 'info')

    return data1

# =============================================================
# =============================================================
def MPff_open(data1, aFilterArgString,**keywords):
    """3D binary morphological opening.
        see MPff_morph for details
        """
    return MPff_morph(data1, aFilterArgString,**keywords)



# =============================================================
# =============================================================
def MPff_round(data1, aFilterArgString,**keywords):
    """round to nearest integer"""
    
    import numpy as np
    return np.around(data1)




# =============================================================
# =============================================================
def MPff_resample(data1, aFilterArgString,**keywords):
    """resample image by a constant factor. if header is given as keyword, the header meta info dim and pixdim  are updated accordingly
        'scale=1'   resampling factor. e.g. 'scale=2' will double the size
    """
    import scipy.ndimage
    
    fLogger=None
    fHeader=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'header' in keywords: fHeader=keywords['header']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'scale': (0,1000,1),}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
 
    data2=scipy.ndimage.zoom(data1,aParDict['scale'])
    aLogStr="re-scale image by factor %i to new size: %s." %(aParDict['scale'],str(data2.shape))

    # --- update header info
    if fHeader:
        fHeader['dim'][1:4]=aBufNew.shape
        fHeader['pixdim'][1:4]=[kk/fScale for kk in hdr['pixdim'][1:4] ]

        aLogStr+="Updated header info (new pixdim[1:4] = %s)" %(str(hdr['pixdim'][1:4]))

    Plib_log.logMsg(fLogger,aLogStr,'info')

    return data2

# =============================================================
# =============================================================
def MPff_scale(data1, aFilterArgString,**keywords):
    """scale image intensities with a scalar factor
    NOTE: if data is of type int, it will be cast to float32
    'factor=1.0' factor to multiply intensities with
    """

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    
    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'factor': (-np.inf,np.inf,1.0)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    # --- cast to float
    if not (np.issubdtype(data1.dtype, np.float32) or np.issubdtype(data1.dtype, np.float64)):
        Plib_log.logMsg(fLogger,"MPff_scale: data array is not float. Will cast to float32." ,'info')
        data1=data1.astype(np.float32,copy=False)

    data1*=aParDict['factor']
    Plib_log.logMsg(fLogger,"scale by factor %f. New range = %f - %f" %(aParDict['factor'], np.min(data1), np.max(data1)),'info')

    return data1

# =============================================================
# =============================================================
def MPff_selmedian(data1, aFilterArgString,**keywords):
    """selective median filter, applied only to target label (range)
          'kernel=3': kernel size for median filter
          'reps=1' : number of repetitions
          'target=1' : target label to apply to, i.e. only voxels of this label will be filtered
    """
    import scipy.ndimage

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'kernel':(0,300,3) ,'reps':(0,100,1), 'target': (-np.inf,np.inf,1)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    # ToDo:  support a range of target labels.
    data2=np.zeros(data1.shape)
    for kk in range(aParDict['reps']):
        scipy.ndimage.filters.median_filter(data1,size=aParDict['kernel'],output=data2)
        aBuf=np.logical_or(data1==aParDict['target'],data2==aParDict['target'])
        aCount=np.count_nonzero(np.logical_and(aBuf,data2!=data1))
        data1[aBuf]=data2[aBuf]
        aLogStr='label %i, filter size %i, %i.pass: replaced %i voxels' %( aParDict['target'],aParDict['kernel'], kk+1,aCount)
        Plib_log.logMsg(fLogger,aLogStr,'info')
        if aCount<1 and kk<aParDict['reps']-1:
            Plib_log.logMsg(fLogger,'MPff_selmedian: no change. skipping remaining iterations','info')
            break
        
        aBuf = []

    return data1
# =============================================================
# =============================================================
def MPff_seldilate(data1, aFilterArgString,**keywords):
    """selective dilation filter, applies grayscale dilation but only into target label (range)
    and only from dedicated source labels
          'kernel=3': kernel size for median filter
          'reps=1' : number of repetitions
          'target=1' : target label to apply to, i.e. only voxels of this label will be filtered
          'source=' : label range to allow dilation (dilated labels will be filtered against this range)
    """
    import scipy.ndimage
    import re
    import nibabel as nib
    import MPlib_FileIO

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'header' in keywords: fHeader = keywords['header']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'binary': (0,1,1),  'kernel':(0,300,3) ,'reps':(0,10000,1), 'target': (-np.inf,np.inf,[]),
                   'source': (-np.inf,np.inf,[])}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    data2=np.copy(data1)

    aArgStr2 = 'dilate, reps=1, kernel=%i, binary=%i' %(  aParDict['kernel'], aParDict['binary'])
    aROI = ROIBuild(data2, aParDict['target'])
    if aParDict['source']: aSourceROI = np.logical_or(aROI, ROIBuild(data2,aParDict['source']))
    else: aSourceROI = None

    for kk in range(aParDict['reps']):
        # --- identify target label
        aROI = ROIBuild(data2,aParDict['target'])
        aCount = np.count_nonzero(aROI)
        Plib_log.logMsg(fLogger, 'MPff_seldilate: iteration %i of %i: target labels found: %i' %(kk+1,aParDict['reps'],aCount ) , 'info')
        if aCount<1 and kk<aParDict['reps']-1:
            Plib_log.logMsg(fLogger,'MPff_seldilate: no target labels remain. skipping remaining iterations','info')
            break
        # --- clear target label in working copy
        data3 = np.copy(data2)
        data3[aROI>0] = 0
        if aSourceROI is not None: data3[~aSourceROI] = 0
        # --- apply non-specific dilation
        data4 = MPff_morph(data3, aArgStr2,log=fLogger)
        # filter non-source labels
        # only keep the labels that overlap with target & only nonzero
        aXFerROI = np.logical_and(aROI,data4>0)
        data2[aXFerROI] = data4[aXFerROI]
        aReplaceCount =  np.count_nonzero(aXFerROI)
        aLogStr='MPff_seldilate: iteration %i: replaced %i voxels' %( kk+1,aReplaceCount)
        Plib_log.logMsg(fLogger,aLogStr,'info')
        if aReplaceCount<1:
            Plib_log.logMsg(fLogger,'no further effect. Stopping. %i voxels not reachable from specified src labels' %aCount,'info')
            break

    return data2

# =============================================================
# =============================================================
def MPff_selmedian_fill_holes(data1, aFilterArgString,**keywords):
    """ fill holes with median of neighborhood. Will leave outside boundaries untouched.
        'kernel=3': kernel size for median filter
        'target=1' : target label to apply to, i.e. only voxels of this label will be filtered
        """
    import scipy.ndimage


    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'kernel':(0,300,3) , 'target': (-np.inf,np.inf,1)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    data2=scipy.ndimage.filters.median_filter(data1, size=aParDict['kernel'])

    aBuf=scipy.ndimage.morphology.binary_fill_holes(data1 != aParDict['target'])
    aBuf = np.logical_and(aBuf, data1 == aParDict['target'])
    data1[aBuf] = data2[aBuf]
    aCount = np.count_nonzero(aBuf)
    aLogStr = "(label %i, size %i): replaced %i voxels" % (aParDict['target'], aParDict['kernel'], aCount)
    Plib_log.logMsg(fLogger, aLogStr, 'info')

    return data1

# =============================================================
# =============================================================
def MPff_sobedge(data1, aFilterArgString,**keywords):
    """sobel edge filter along ALL axes. Not recommended for binary objects. use filter option binedge instead.
       'thresh=0' : percentile to threshold the sobel output (to reduce thick lines)
    """
    import scipy.ndimage

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'thresh':(0.0,100.0,0.0) } # threshold as percentile
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    # sobel operator / edge detector. arg=(reps, binarize flag)
    #scipy.ndimage.filters.sobel(data1,output=data2)
    aBuf1=scipy.ndimage.filters.sobel(data1,axis=0)
    aBuf2=scipy.ndimage.filters.sobel(data1,axis=1)
    aBuf3=scipy.ndimage.filters.sobel(data1,axis=2)
    data2=np.abs(aBuf1)+np.abs(aBuf2)+np.abs(aBuf3)
    aLogStr = ""
    aBuf1 = []
    aBuf2 = []
    aBuf3 = []
    # if 2nd arg is >0 we binarize after, since sobel will generate negative values that are often not of iterest if using as an edge detector
    if aParDict['thresh']>0:
        # just nonzero will cause too thick a line. Use 2nd arg as threshold or percentile
        data2=np.abs(data2)
        aEThresh=np.percentile(data2,aParDict['thresh'])
        data2=(data2 > aEThresh)
        aLogStr+=' thresholded at %.1f percentile = %.1f' %(aParDict['thresh'],aEThresh)

    LogStr+=".NZC= %i" %(np.count_nonzero(data2))
    Plib_log.logMsg(fLogger,aLogStr,'info')
    return data2


# =============================================================
# =============================================================
def MPff_shift(data1, aFilterArgString,**keywords):
    """shift entire image range to bring min or max to given value
    'min=0' will shift so that min(data) == 0
    'max=100' will shift so that max(data) == 100
    Note only specify one or the other. If both then max is ignored.
    """

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'min': (-np.inf,np.inf,0),'max': (-np.inf,np.inf,0)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    if 'min' in aFilterArgString and 'max' in aFilterArgString:
        Plib_log.logMsg(fLogger,"both min & max specified; can only do one. choosing min." ,'warning')
        aChoiceStr='min'
        aTargetVal=aParDict['min']
        aOffset=aTargetVal-np.min(data1)
    else:
        if 'min' in aFilterArgString:
            aChoiceStr='min'
            aTargetVal=aParDict['min']
            aOffset=aTargetVal-np.min(data1)

        if 'max' in aFilterArgString:
            aChoiceStr='max'
            aTargetVal=aParDict['max']
            aOffset=aTargetVal-np.max(data1)

    Plib_log.logMsg(fLogger, "shifting range by %.1f to bring %s to %.1f" %(aOffset,aChoiceStr,aTargetVal), 'info')

    data1+=aOffset
    return data1
# =============================================================
# =============================================================
def MPff_slice(data1, aFilterArgString,**keywords):
    """extract subvolume from multi-dimensional image
        'dim=0': dimension along which to slice (0,1...)
        'slice=(1-3,5)': range string or keyword 'all'
    Note: while dimensions and voxel size are adjusted when extracting a subvolume, but there is no update/offset to
          the origin to maintain the same position in physical space.
    header: pass header dict to be updated with new dimension & pixdim
    updateOrigin (True) : adjust origin position for extracted subvolume (only if header is passed, feasible only
                          if 'slice' defines a coherent subvolume (contiguous slices)

    """
    import MPlib_Image

    fLogger=None
    fHeader=None
    fUpdateOrigin = True
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'header' in keywords: fHeader=keywords['header']
        if 'updateOrigin' in keywords: fUpdateOrigin=keywords['updateOrigin']

    # ---- convert & verify args, type and range (min,max,default):
    aOrigShape=data1.shape
    fArgTemplate={ 'dim': (0,7,0) , 'slice': ()} # NIFTI supports up do 7-dimensions:
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    # support keyword 'all': may come back from string parser as 'all' or '['all']
    if 'all' in aParDict['slice']: aParDict['slice']=list(range(aOrigShape[aParDict['dim']]))
    Plib_log.logMsg(fLogger,'MPff_slice: extracting %i slice(s) along dimension %i from array of shape %s'
                     %( len(aParDict['slice']) ,aParDict['dim'],str(data1.shape)),'info')

    # ---- slice image array
    data2 = np.squeeze(np.take(data1,aParDict['slice'],axis=aParDict['dim']))

    # ---- update header dim & pixdim:
    if fHeader:
        # --- adjust header dimension field
        aDim = list(fHeader['dim'])
        aDim = [len(data2.shape)] + list(data2.shape)
        aDim [len(aDim ):8]=[1]*(8-len(aDim)) # pad back up to size 8
        fHeader['dim']= aDim
        # shift origin by the amount of cropped volume "at the top", i.e. from 0 to the smallest slice number
        # note this makes sense only if aParDict['slice'] is a consecutive block.
        if fUpdateOrigin:
            ijk2ras=Plib_nifti.NIFTIGetOrientationMatrix(fHeader)
            aP0 = np.matmul( ijk2ras, np.array([0,0,0,1]) )
            aBuf=[0,0,0,1.0]
            aBuf[aParDict['dim']]=np.min(aParDict['slice'])
            aP1 = np.matmul(ijk2ras, aBuf)
            aOrigin = np.array( [fHeader['qoffset_x'],fHeader['qoffset_y'],fHeader['qoffset_z'],1])
            aOriginUpdated = aOrigin + (aP1-aP0)
            fHeader['qoffset_x'] = aOriginUpdated[0]
            fHeader['qoffset_y'] = aOriginUpdated[1]
            fHeader['qoffset_z'] = aOriginUpdated[2]
        # --- adjust header pixdim field (if dimensionality changes)
        # if only 1 slice is extracted, then that dimension is collapsed:
        if len(aParDict['slice'])<2:
            aPixDim = list(fHeader['pixdim'])
            aPixDim.pop(1+aParDict['dim'])
            fHeader['pixdim']=aPixDim+[0] # pad back up to full size

    return data2


def MPff_slope(data1, aFilterArgString,**keywords):
    """apply/set a slope/intercept in the NIFTI header
        'slope=1': value for scl_slope
        'intercept=0': value for scl_inter
        'cal_min=0' : value for cal_min
        'cal_max=0': value for cal_max
    header: pass header dict to be updated
    It is recommended to set cal_min,cal_max to 0 or else ensure the values remain feasible after applying a new
    scaling factor. Having cal_ values out of range can cause issues when reading/displaying NIFTI images in
    3rd party apps.
    """
    import MPlib_Image

    fLogger=None
    fHeader=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'header' in keywords: fHeader=keywords['header']

    # ---- convert & verify args, type and range (min,max,default):
    if not fHeader:
        Plib_log.logMsg(fLogger, 'MPff_slope: missing header, cannot apply slope','warning')
        return data1
    fArgTemplate={ 'slope': (-np.inf, np.inf,1) , 'intercept': (-np.inf, np.inf,0),
                   'cal_min': (-np.inf, np.inf,0), 'cal_max': (-np.inf, np.inf,0)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    try: fHeader['scl_slope'] = aParDict['slope']
    except Exception as aErr:  Plib_log.logMsg(fLogger, 'MPff_slope: failed to apply slope (%s)' %str(aErr),'warning')
    try: fHeader['scl_inter'] = aParDict['intercept']
    except Exception as aErr:  Plib_log.logMsg(fLogger, 'MPff_slope: failed to apply intercept (%s)' %str(aErr),'warning')
    try: fHeader['cal_min'] = aParDict['cal_min']
    except Exception as aErr:  Plib_log.logMsg(fLogger, 'MPff_slope: failed to apply intercept (%s)' %str(aErr),'warning')
    try: fHeader['cal_max'] = aParDict['cal_max']
    except Exception as aErr:  Plib_log.logMsg(fLogger, 'MPff_slope: failed to apply intercept (%s)' %str(aErr),'warning')

    return data1

# =============================================================
# =============================================================
def MPff_sobel(data1, aFilterArgString,**keywords):
    """sobel edge filter along given axis
        'axis=-1'   The axis of input along which to calculate. as used in scipy.ndimage.filters.sobel
        """
    import scipy.ndimage

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'axis':(-1,2,-1) }
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)

    data2=scipy.ndimage.filters.sobel(data1, axis=aParDict['axis'])
    aLogStr = "(axis %i): NZC=%i" % (aParDict['axis'],np.count_nonzero(data2))
    Plib_log.logMsg(fLogger, aLogStr, 'info')

    return data2


# =============================================================
# =============================================================
def MPff_thresh(data1, aFilterArgString,**keywords):
    """  threshold between  >min and <=max
        'min=-inf'  lower threshold
        'max=+inf'  upper threshold
        e.g. 'thresh, min=0' returns data>0
        e.g. 'thresh, max=20' returns data<=20
        e.g. 'thresh, min=1, max=20' returns data between 1-20 (>1, <=20)
        e.g. 'thresh, min=0.75*otsu will threshold at 75% of the Otsu automated threshold
    """

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']

    # --- convert & verify args, type and range (min,max,default):
    fArgTemplate={ 'min': (-np.inf,np.inf,-np.inf), 'max':(-np.inf,np.inf,np.inf), 'mask':(0,1,0)}
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    # mask: flag, of set (=1), the data within range is left, not binarized, data outside is set to 0


    # we run both the generic parsing via ParseArgString() and the specific overrides below:

    # -- must capture otsu before trying to parse the argstring
    if 'otsu' in aFilterArgString:
        import re
        import MPlib_Image
        aOtsuThresh=MPlib_Image.Otsu(data1)
        for xx in aFilterArgString.split(','):
            if 'min' in xx: we1 = re.match('min=([0-9\.*\\+\-\/]*otsu[0-9\.*\\+\-\/]*)', xx.strip());
            if 'max' in xx: we2 = re.match('max=([0-9\.*\\+\-\/]*otsu[0-9\.*\\+\-\/]*)', xx.strip());


        try: aMinValStr=we1.group(1)
        except: pass
        else:
            try: aMinVal=eval(aMinValStr.replace('otsu','%f' %(aOtsuThresh) ))
            except: Plib_log.logMsg(fLogger,'could not parse filter string for min: %s ' %(aMinValStr),'warning')
            else: aParDict['min']=aMinVal

        try: aMaxValStr=we2.group(1)
        except: pass
        else:
            try: aMaxVal=eval(aMaxValStr.replace('otsu','%f' %(aOtsuThresh) ))
            except:  Plib_log.logMsg(fLogger,'could not parse filter string for max: %s ' %(aMaxValStr),'warning')
            else: aParDict['max']=aMaxVal

    aLogStr = " %f>x<=%f " % (aParDict['min'], aParDict['max'])

    if aParDict['mask']:
        aLogStr+="( masking)"
        data2=np.copy(data1)
        data2[np.logical_or(data1<=aParDict['min'], data1>=aParDict['max'])]=0
    else:
        data2=np.logical_and(data1>aParDict['min'], data1<=aParDict['max'])

    aLogStr+=",kept %i voxels" %( np.count_nonzero(data2>0))
    Plib_log.logMsg(fLogger,aLogStr,'info')

    return data2


# =============================================================
# =============================================================
def MPff_valchange(data1, aFilterArgString,**keywords):
    """change individual image value(s) or value ranges
     provide a pair of label values search/replace
     note: this function is NOT intended for large ranges of values like 3-40000 etc. because the range is expanded into a list and processed sequentially. For large ranges use MPff_clip or MPff_thresh.
     note: supports removal of non-numeric nan,inf and -inf, e.g. in=nan will remove nan entries
        'in=()' : labels of ROI labels to change
        'out=0' : label value to assign to ROI
      e.g.  'valchange,in=1,out=2' will replace all labels 1 with value 2
      e.g.  'valchange,in=inf,out=2' will replace all labels 1 with value 2
      e.g.  'valchange, in=(3-5,nan,-inf,inf,88), out=14' will assign label 14 to values 3,4,5,88 and also to voxels with value nan,inf or -inf
    """

    fLogger=None
    aDataOut=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
    
    # --- convert & verify args, type and range (min,max,default):
    # note that strings 'inf' and 'nan' will be correctly parsed
    fArgTemplate={ 'in':(-np.inf,np.inf,[]), 'out':(-np.inf,np.inf,0) }
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    
    # using excplicit == search for special values Inf and Nan does not work reliably (Inf yes, nan no). So better practice is to use np.isinf and np.isnan, which requires an explicit check for Inf and Nan as search values. Note that np.isinf will return true for both inf and NINF (-inf). So the removal of inf,0 does not distinguish the two. If you wish to specifically remove only one, call '-inf,0' which removes only -inf. To remove only +inf, first change -inf to something else, then call 'inf,0'
    # for large ranges we provide a separate "range" parameter, else single loop becomes inefficient
    
    aLogStr=''
    aMask=ROIBuild(data1,aParDict['in'] )
    data1[aMask]=aParDict['out']

    aLogStr+='changed %i voxels to %i' %(np.count_nonzero(aMask),aParDict['out'] )
    Plib_log.logMsg(fLogger,aLogStr  ,'info')

    return data1

# =============================================================
# =============================================================
def MPff_vardef(data1, aFilterArgString,**keywords):
    """assign new variable with copy of current data. A filter series always applies a step to the current data. MPff_vardef and MPff_vareval can be used to hold multiple copies in memory to perform more complex pipelines. See  MPff_vareval for details.
        'varname=MyVar' : save copy of data in user variable 'MyVar'
        note: expects variable dictionary passed as var= keywords
    """

    fLogger=None
    aDataOut=None
    fVarDict=None
    fReservedVar=[] # variable names reserved and not avail.
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'var' in keywords: fVarDict=keywords['var']
        if 'reserved' in keywords: fReservedVar=keywords['reserved']

    # --- convert & verify args, type and range (min,max,default):
    # note that strings 'inf' and 'nan' will be correctly parsed
    fArgTemplate={ 'varname':('RegEx:\w+','X') }
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    aParDict['varname']=aParDict['varname'].strip()


    if aParDict['varname'] in fReservedVar:
        Plib_log.logMsg(fLogger, "Variable name %s is reserved and not avail. as user-defined variable. " %(aParDict['varname']) , 'warning')
        return data1

    if fVarDict==None:
        Plib_log.logMsg(fLogger, "No varDict defined." , 'error')
    if not isinstance(fVarDict,dict):
        Plib_log.logMsg(fLogger, "invalid varDict type, expected dictionary." , 'error')
    if aParDict['varname'] in fVarDict:
        Plib_log.logMsg(fLogger, "variable %s exists. overwriting." %(aParDict['varname']), 'info')
    try:
        fVarDict[aParDict['varname']]=np.copy(data1)
    except:
        Plib_log.logMsg(fLogger, "could not assign variable %s" %(aParDict['varname']), 'warning')
    else:
        Plib_log.logMsg(fLogger, "copied current data to variable %s" %(aParDict['varname']), 'info')
    return data1

# =============================================================
# =============================================================
def MPff_varclear(data1, aFilterArgString,**keywords):
    """release/clear user variable from memory, clear from dict
        'varclear, varname=MyVar' will remove variable MyVar
        note: expects variable dictionary passed as var= keywords
    """

    fLogger=None
    aDataOut=None
    fVarDict=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'var' in keywords: fVarDict=keywords['var']

    # --- convert & verify args, type and range (min,max,default):
    # note that strings 'inf' and 'nan' will be correctly parsed
    fArgTemplate={ 'varname':('') }
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    aParDict['varname']=aParDict['varname'].strip()

    if fVarDict==None:
        Plib_log.logMsg(fLogger, "No varDict defined." , 'error')
    if not isinstance(fVarDict,dict):
        Plib_log.logMsg(fLogger, "invalid varDict type, expected dictionary." , 'error')
    if not aParDict['varname'] in fVarDict:
        Plib_log.logMsg(fLogger, "variable %s does not exist. ignored." %(aParDict['varname']), 'info')
        return data1
    try:
        del fVarDict[aParDict['varname']]
    except:
        Plib_log.logMsg(fLogger, "could not delete variable %s" %(aParDict['varname']), 'warning')
    else:
        Plib_log.logMsg(fLogger, "cleared variable %s" %(aParDict['varname']), 'info')
    
    return data1
# =============================================================
# =============================================================
def MPff_vareval(data1, aFilterArgString,**keywords):
    """ evaluate variable expression wih user variables.
        evaluate expression built with vardef variables. This is limited to numpy operators and functions, so we expect the 'expr' to follow numpy syntax, e.g. "np.logical_and(AA+BB,BB-CC)" etc.
        'expr=MyVar+MyOtherVar'
        note: expects variable dictionary passed as var= keywords

    """

    fLogger=None
    aDataOut=None
    fVarDict=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'var' in keywords: fVarDict=keywords['var']

    # --- convert & verify args, type and range (min,max,default):
    # note that strings 'inf' and 'nan' will be correctly parsed
    fArgTemplate={ 'expr': '' } # we allow any string. Note that ParseArgString() will suppress interpreting () as list if the template is '' instead of the regular tuple
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    if fVarDict==None:
        Plib_log.logMsg(fLogger, "No varDict defined." , 'error')
    if not isinstance(fVarDict,dict):
        Plib_log.logMsg(fLogger, "invalid varDict type, expected dictionary." , 'error')
    # recursively parse & evaluate the expression:
    # +,- can be evaluated directly, () and pairs of * (left to right) are recursed on:
    #aRes=EvalRecursive(aParDict['expr'],fVarDict)

    aExpr=aParDict['expr'][:]
    # sort variable by name length and replace longest first, otherwise we may get duplicate matches when one variable name contains another.
    aVarNames=list(fVarDict.keys())
    aVarNames.sort(key=len, reverse=True)
    # self needs to be substituted with current data1:
    aExpr=aExpr.replace('self','data1')
    for zz in aVarNames: aExpr=aExpr.replace(zz,"fVarDict['%s']"%(zz))
    try: data2=eval(aExpr)
    except:
        Plib_log.logMsg(fLogger, "Could not evaluate expression: %s" %(aExpr) , 'warning')
        return data1
    else:
        Plib_log.logMsg(fLogger, "evaluated expression %s. NZC=%i" % (aParDict['expr'],np.count_nonzero(data2)), 'info')
        return data2

# =============================================================
# =============================================================
def MPff_varload(data1, aFilterArgString,**keywords):
    """ load/copy content of user variable to current data
        'varname=MyVar' will copy contents of variable MyVar to data1
        note: expects variable dictionary passed as var= keywords
        """

    fLogger=None
    aDataOut=None
    fVarDict=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'var' in keywords: fVarDict=keywords['var']

    # --- convert & verify args, type and range (min,max,default):
    # note that strings 'inf' and 'nan' will be correctly parsed
    fArgTemplate={ 'varname':'' }
    aParDict=ParseArgString(aFilterArgString,template=fArgTemplate,log=fLogger)
    aParDict['varname']=aParDict['varname'].strip()
    if fVarDict==None:
        Plib_log.logMsg(fLogger, "No varDict defined." , 'error')
    if not isinstance(fVarDict,dict):
        Plib_log.logMsg(fLogger, "invalid varDict type, expected dictionary." , 'error')
    if not aParDict['varname'] in fVarDict:
        Plib_log.logMsg(fLogger, "variable %s does not exist. ignored." %(aParDict['varname']), 'info')
        return data1
    data1 = np.copy(fVarDict[aParDict['varname']])
    try:
        data1=np.copy(fVarDict[aParDict['varname']])
    except:
        Plib_log.logMsg(fLogger, "could not read variable %s" %(aParDict['varname']), 'warning')
    else:
        Plib_log.logMsg(fLogger, "re-assigned current data with content of variable %s" %(aParDict['varname']), 'info')
    return data1


# =============================================================

def BuildTmpVarName(fRoot, fVarDict):
    # build a tmp variable name not yet in fVarDict:
    yy=1
    aTmpVarName=fRoot+'%03d'%(yy)
    while aTmpVarName in fVarDict:
        yy+=1
        aTmpVarName=fRoot+'%03d'%(yy)
    return aTmpVarName

# =============================================================
def ParseRangeString(fValString,**keywords):
    """ parses string with range,e.g. 3-10 or -22--3. returns list or original string if no range is found"""
    import re

    fLogger=None
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']

    aRes=fValString
    fMaxRange=50000
    aRangeStringMatch=re.match('(\-*[0-9]+)\-(\-*[0-9]+)',fValString)
    if aRangeStringMatch:
        try:
           aRVal=( int(float(aRangeStringMatch.group(1))),int(float(aRangeStringMatch.group(2)))+1)
        except:
            Plib_log.logMsg(fLogger,"parsing range failed for valstring '%s' " %(fValString),'warning')
        else:
            if (aRVal[1]-aRVal[0])>fMaxRange:
                Plib_log.logMsg(fLogger,"range exceeds max. expansion size (%i).not expanding " %(fMaxRange),'warning')
                return fValString
            else: aRes=list(range(aRVal[0],aRVal[1]))
    return aRes
# =============================================================
def ParseArgString(fFilterArgString,**keywords):
    """ parses string with key-value pairs into dict
    e.g. 'MyFunc, arg1=val1, arg2=val2' --> { 'function':MyFunc, 'arg1':val1, 'arg2':val2 }
    type conversions specified via Template keyword: template=fTemplateDict, where the fTemplateDict has the key-value pairs with the desired types,
    fTemplate: provides type and valid range check e.g. 'arg1': (0,1,0) = min, max, default.
    """
    import re

    fLogger=None
    fTemplate=None
    fSeparator=','
    fNonFilter=False # true if parsing for non-filter use, will skip the 'name' assignment
    fCaseSensitive = False  # if False all args (keys & values) are converted to lowercaase

    #fRangeSeparator='-' # separator within values
    fOn_fail='warning' # behavior for argstring parser for invalid args (via logger exception)
    # we must expand: if we don't, subsequent type conversion etc. will fail.
    #fExpandRange=True # flag to request or cancel the automated expansion of a 'A-B' range into a vector. Some methods (e.g. valchange, in=-inf-0) may choose to implement their own interpretation, e.g. the range in='-inf-0'  cannot be expanded.
    
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'separator' in keywords: fSeparator=keywords['separator']
        #if 'rangesep' in keywords: fRangeSeparator=keywords['rangesep']
        if 'template' in keywords: fTemplate=keywords['template']
        if 'nonfilter' in keywords: fNonFilter = keywords['nonfilter']
        if 'caseSensitive' in keywords: fCaseSensitive = keywords['caseSensitive']

        if 'on_fail' in keywords: fOn_fail=keywords['on_fail']
        #if 'expand_range' in keywords: fExpandRange=keywords['expand_range']


    # ---- first element up to , is filter name:
    # ---- split by separator and strip trailing spaces:
    if fCaseSensitive: aBuf=[xx.strip() for xx in fFilterArgString.split(fSeparator)]
    else: aBuf=[xx.strip().lower() for xx in fFilterArgString.split(fSeparator)]

    if len(aBuf)<1:
        Plib_log.logMsg(fLogger,"cannot parse argument string. Expected format (filtername, arg1=..., arg2=...) but received: %s" %(fFilterArgString),'error')

    # ---- extract main function name
    if fNonFilter: aRes={}
    else:
        aRes={'name':aBuf[0] }
        #      all filter functions have a "MPff_" prefix:
        if not aRes['name'].startswith('MPff_'): aRes['name']='MPff_'+str(aRes['name'])
        else: aRes['name']=str(aRes['name'])


    # the remainder with args may have lists or ranges as values, so a simple separation via
    # would not be robust. Instead we use '=' as the indicator, which must always be there.
    # each element in aBuf[1:] should match '*=*', so if one has '=' missing, then it was a bracket list wrongly taken apart: we then reassemble
    ii=0
    while ii<len(aBuf):
        if not '=' in aBuf[ii] and ii>1:
            aBuf[ii-1]+=','+aBuf.pop(ii) # move&join item ii back to ii-1
        else: ii=ii+1


    for xx in aBuf:
        aKeyValPair=re.search('(\w+) *\= *(.+)',xx)
        if aKeyValPair:
            try:
                aKey=aKeyValPair.group(1).strip()
                aRes[aKey]= aKeyValPair.group(2).strip()
            except: Plib_log.logMsg(fLogger,"cannot parse key-value pair: %s" %(xx),'warning')
            else:
                # we also support lists via brackets ():
                aBrackeltListMatch=re.match('\((.+)\)',aRes[aKey])
                if aBrackeltListMatch:
                    # if the template is NOT a tuple,just a str, then we do NOT interpret brackets as lists:
                    if aKey in fTemplate and isinstance(fTemplate[aKey],str):
                        aRes[aKey]=ParseRangeString(aRes[aKey])
                    else:
                        aRes[aKey]=aBrackeltListMatch.group(1).split(',')
                        # check for ranges within the list
                        aBuf=[]
                        for yy in aRes[aKey]:
                            aRange=ParseRangeString(yy)
                            if isinstance(aRange,list): aBuf+=aRange
                            else: aBuf.append(aRange)
                        try: aBuf=sorted([int(xx) for xx in aBuf])
                        except: Plib_log.logMsg(fLogger,"failed to convert range list to int" ,'warning')
                        aRes[aKey]=aBuf
                else:
                    # support special case of a range & support strings (whitespace) in quotes:
                    aRes[aKey]=StripQuotation(ParseRangeString(aRes[aKey]))
                    
    # ---- type conversion & value check via template
    if fTemplate:
        aRes=ConvertAndVerifyArgDict(aRes, fTemplate,log=fLogger,on_fail=fOn_fail)

    return aRes
# =============================================================
def StripQuotation(fString):
    # removes quotation characters IF found at both ends of string
    if not isinstance(fString, str): return fString
    aBuf=fString.strip()
    if len(aBuf)<2 or not isinstance(aBuf, str): return aBuf
    if (aBuf.startswith("'") and aBuf.endswith("'")) or (aBuf.startswith('"') and aBuf.endswith('"')):
        aBuf=aBuf[1:-1:]
    return aBuf
# =============================================================
def CheckValueRange(fValue,fTemplate,**keywords):
    """ checks single value (int,float,string) against template
    fTemplate = (min,max, default) for numerical (int/float) and ('val1','val2','RegEx:pattern','...','default') for strings
    returns tuple (value, match=True/False). if match=False the template default is returned
    """
    import re

    fLogger=None
    fExceptionType='warning'
    if keywords:
        if 'log' in keywords: fLogger=keywords['log']
        if 'on_fail' in keywords: fExceptionType=keywords['on_fail']

    if not fTemplate or len(fTemplate)<2 or not isinstance(fTemplate,(list,tuple)):
        Plib_log.logMsg(fLogger,"insufficient template for value QC. returning original (%s)" %(str(fValue)),fExceptionType)
        return (fValue,True)
    
    # ---- type conversion
    if isinstance(fTemplate[0],float):
        try:
            fValue=float(fValue)
        except Exception as aErr:
            Plib_log.logMsg(fLogger,"template-based type conversion to float failed for : %s (%s)" %(str(fValue),aErr),fExceptionType)
            return (fTemplate[-1],False)
    if isinstance(fTemplate[0],int):
        try:
            fValue=int(float(fValue))
        except Exception as aErr:
            Plib_log.logMsg(fLogger,"template-based type conversion to int failed for : %s (%s)" %(str(fValue),aErr),fExceptionType)
            return (fTemplate[-1],False)

    # -- check valid range
    if isinstance(fValue,int) or isinstance(fValue,float):
        if fValue<fTemplate[0] or fValue>fTemplate[1]:
            return (fTemplate[-1],False)
        else: return (fValue,True)
    else: # string
        if fValue in fTemplate: return (fValue,True) # string matches template exactly
        # check against RegEx patterns (if any)
        aRegExPatterns=[yy.replace('RegEx:','') for yy in fTemplate if 'RegEx:' in yy]
        for yy in aRegExPatterns:
            if re.match(yy,fValue): return (fValue,True)
        # still here: no match
        return (fTemplate[-1],False)

# =============================================================
def ConvertAndVerifyArgDict(fArgDict, fTemplate,**keywords):
    """ checks each key-value pair in fArgDict against fTemplate
    # converts to same type and verifies valid range
    # fTemplate has tuple with (min,max,default), e.g. { 'rep': (0,1000,1), 'sigma':(0.0,100.0,1.0), 'order':(0,2,0)}
    # for lists/ranges the min max applies to each element
    # for strings the template tuple defines a list of valid options, the 1st entry being default, or a regEX defining a valid pattern
    #('string1','string2','RegEx:.+?\=.+?',...,'default')
    # non-matches: template keys missing in fArgDict will be added with default value, fArgDict keys not in the template are ignored, unless ignore_unmatched=False
    """
    import copy

    fExceptionType='warning'
    fLogger=None
    fListDelim='-'
    fIgnoreUnmatched=True # suppress warning if parameter is not in template
    
    if keywords:
        if 'on_fail' in keywords: fExceptionType=keywords['on_fail']
        if 'ignore_unmatched' in keywords: fIgnoreUnmatched=keywords['ignore_unmatched']
        if 'log' in keywords: fLogger=keywords['log']
        if 'list_delimiter' in keywords: fListDelim=keywords['list_delimiter']

    # -- initialize res dict with defaults
    aRes=copy.deepcopy(fArgDict)
    if not fTemplate:
        Plib_log.logMsg(fLogger,"no template provided. leaving unchanged" ,fExceptionType)
        return aRes

    for xx in fArgDict:
        if xx in fTemplate:
 
            # ---- value check against allowed values/ranges from template:
            if isinstance(aRes[xx],list):
                for ii,yy in enumerate(aRes[xx]):
                    (aBuf,aMatch)=CheckValueRange(yy,fTemplate[xx])
                    if not aMatch: Plib_log.logMsg(fLogger,"parameter '%s[%i]=%s' is out of range. using default." %(xx,ii,str(yy)),fExceptionType)
                    aRes[xx][ii]=aBuf
            else: # single value
                
                (aBuf,aMatch)=CheckValueRange(aRes[xx],fTemplate[xx])
                if not aMatch: Plib_log.logMsg(fLogger,"parameter '%s=%s' is out of range. using default" % (xx,str(aRes[xx])),fExceptionType)
                aRes[xx]=aBuf

        else:
            if not fIgnoreUnmatched: Plib_log.logMsg(fLogger,"parameter %s not in template. unchanged" %(xx),'warning')

    # ---- for fTemplate keys missing altogether: add the default value

    for xx in fTemplate:
        if not xx in fArgDict:
            # if template is a string, i.e. not a tuple with (min,max,default):
            if isinstance(fTemplate[xx],str): aRes[xx]=fTemplate[xx]
            else: aRes[xx]=fTemplate[xx][-1]
            if not fIgnoreUnmatched: Plib_log.logMsg(fLogger,"template parameter '%s' not provided. adding default." %(xx),'info')
        # ---- if the template default is a list, we also convert a scalar to a list:
        if fTemplate[xx] and isinstance(fTemplate[xx][-1],list) and not isinstance(aRes[xx],list):
            aRes[xx]=[aRes[xx]]


    return aRes

# =============================================================
def ROIBuild(fImgData,fLabelList,**keywords):
    """builds binary mask of fImgData for a list of labels. supports inf and nan"""
    from itertools import groupby
    from operator import itemgetter
    
    aKPar={ 'log': None,  # logger object
            'keeplabels': False, # set to true for keeping orig. label values (non binary)
            'rangegroup': 3, # minimal length of consecutive labels to treat as range, <1 to turn off
            'type': np.bool # result datatype
            }
    if keywords:
        for xx in keywords: aKPar[xx]=keywords[xx]


    aResMask=np.zeros(fImgData.shape).astype(aKPar['type'])
    
    # for faster performance we catch large ranges of consecutive labels:
    if aKPar['rangegroup']>1:
        # group consecutive labels together:
        aSortedList=sorted(fLabelList)
        aGroups=[ list(map(itemgetter(1), gg)) for kk, gg in groupby(enumerate(fLabelList), lambda ix : ix[0] - ix[1])]
        aListBuf=set(aSortedList)
        for xx in aGroups:
            if len(xx)>=aKPar['rangegroup']:
                # process range separately and remove from list:
                aResMask[np.logical_and(fImgData>=min(xx), fImgData<=max(xx))]=1
                aListBuf-=set(xx) # remove from set
                aSortedList=list(aListBuf)
    else: aSortedList=fLabelList

    for xx in aSortedList:
        aResMask[fImgData==xx]=1
        if np.isinf(xx) and xx>0: aResMask[np.logical_and(fImgData>0,np.isinf(fImgData))]=1
        if np.isinf(xx) and xx<0: aResMask[np.logical_and(fImgData<0,np.isinf(fImgData))]=1
        if np.isnan(xx): aResMask[np.isnan(fImgData)]=1
        
    
    if aKPar['keeplabels']: return fImgData*aResMask
    return aResMask

# =============================================================
def KernelBuild(fKernelSize,**keywords):
    """build kernel for morphological filter"""
    
    import scipy.ndimage

    aParamSet={'log': None,  # logger object
               'K2D': 0 # >0 for 2D kernel.
               }
    if keywords:
        for xx in keywords: aParamSet[xx]=keywords[xx]


    aFKernel=scipy.ndimage.generate_binary_structure(3, 1)

    # aParamSet['K2D'] indicates a 2D kernel only. aKPar['K2D']=1 is the standard axial, and  aParamSet['K2D']=2 or 3 are 2D kernels in the other planes. Note that this refers to the image array, i.e.the physical vox2RAS is not accounted for here.
    if aParamSet['K2D']>0:
        Plib_log.logMsg(aParamSet['log'],"building 2d kernel in direction=%i" %(aParamSet['K2D'] ) ,'info')
        aFKernel[0,:,:]=False
        aFKernel[2,:,:]=False
    # this iterates/pads the kernel to larger (odd) sizes, effective if fKernelSize>3:
    aFKernel=scipy.ndimage.iterate_structure(aFKernel,int(fKernelSize/2))
    if aParamSet['K2D']>1:
        aFKernel=np.swapaxes(aFKernel,0,aParamSet['K2D']-1)
        Plib_log.logMsg(aParamSet['log'],"kernel axes swapped 0-%i: new shape: %s"%(aParamSet['K2D']-1,str(aFKernel)),'info')

    return aFKernel

# =============================================================
def SingleIslandSplitIterative(aImgData2,**keywords):
    """2nd generation implementation: using an iterative / recursive approach:
        0. analyze object size and shape. Apply eligibility rule (min. size and "non-spherical" shape). IF not eligible return as is
        1. morph. opening 1x
        2. connectivity
        3. 3.1 if > 1 object:
                regrow and relabel, then recurse for each object
           3.2 if 1 object: repeat opening
        """
    import scipy.ndimage
    import scipy.stats

    aKPar={'log': None,  # logger object
           'dim': 3 ,# connectivity dimensionality, default =3
           'connectivity': 2 ,# connectivity type 1=3D cross, 2=cube w/o corners, 3=full cube
           'newLabelOffset': 0, # start new labels here instead of 1
           'openkernel': 3, # kernel for opening to separate islands
           'openreps': 1, # repeats for morph.opening to separate islands
           'open2d': 0, # flag & axis direction for 2D-opening (1=original axis, 2=flip 0-1, 3 =flip 0-2
           'splitsize': 100, # min. size threshold for islands to include in separation
           'upsample': 1, # upsampling factor
           'tracklabel': 1, # variable keeping track of labels assigned
           'maxiter': 100 # ,max.iteration limit for assigning boundary voxels. Should not be reachable. If aborted because of this limit, there will be voxels left unassigned!
           }
    if keywords:
        for xx in keywords: aKPar[xx]=keywords[xx]

    # --- recurse on objects
    # if called with >1 object, we call on each separately and reassemble. This will keep track of new labels assigned
    aObjLabels=np.unique(aImgData2)
    aObjNum=len(aObjLabels)-1 #  background does not count
    if aObjNum<1:
        Plib_log.logMsg(aKPar['log'],"called with empty image. returning" ,'warning')
        return aImgData2

    Plib_log.logMsg(aKPar['log'],"called with %i distinct object labels. iterating" %(aObjNum)  ,'info')
    # to avoid exhausting memory (each recursion creates a copy of image), we crop each object
    # this yields enclosing box for each object:
    # the box is indexed as label-1, i.e. the box for label=3 is aObjBoxes[2]
    #  for unused label
    # note that aImgData MUST be integer
    aObjBoxes=scipy.ndimage.find_objects(aImgData2)
    aRes=np.zeros(aImgData2.shape, dtype=np.int16)
    
    # aCurrentMax keeps track of assigned/reserved labels. We go through in order, i.e. first label processed is label==1, so the returning array from a recursive call is scaled (offset) by aCurrentMax
    aKPar['tracklabel']=np.max(aObjLabels)+1
    for ii,xx in enumerate(aObjBoxes):
            if not xx: continue # boxes for "empty"/unassigned labels
            # do we need a 1-voxel margin at the edges for morph.filters?
            aBuf=aImgData2[aObjBoxes[ii]]
            # save parts of other objects for restore later:
            aRestoreBuf=np.copy(aBuf)
            aRestoreBuf[aBuf==ii+1]=0
            aBuf[aBuf!=ii+1]=0 # remove all other labels
            # box may contain other labels, we care only for label ii+1:
            #aKPar['tracklabel']+=1 # offset increase for each new label
            
            aDataNew=SingleIslandSplitIterative_singleSplit(aBuf,**aKPar)
            # offset to current label (shift everything up, except background label 0):
            aKPar['tracklabel']=max(aKPar['tracklabel'],np.max(aDataNew))
            #aDataNew[aDataNew==aCurrentMax-1]=0 # restore background
            print(("aDataNew labels are ",np.unique(aDataNew)))
            print(("aKPar['tracklabel'] after splitting label : ",ii+1, aKPar['tracklabel']))
            # restore the orig. other objects:
            # since the two images are mutually exclusive we can just add:
            aDataNew+=aRestoreBuf
            # update the current max label:
            #aKPar['tracklabel']=np.max(aDataNew)
            # insert back into main result:
            aRes[aObjBoxes[ii]]=aDataNew

    # if still here we have only 1 object
    print ("SingleIslandSplitIterative returning ")

    return aRes

# =============================================================
def SingleIslandSplitIterative_singleSplit(aImgData2,**keywords):
    # cycle through all objects

    import scipy.stats
    
    aKPar={'log': None,  # logger object
           'dim': 3 ,# connectivity dimensionality, default =3
           'connectivity': 2 ,# connectivity type 1=3D cross, 2=cube w/o corners, 3=full cube
           'newLabelOffset': 0, # start new labels here instead of 1
           'openkernel': 3, # kernel for opening to separate islands
           'openreps': 1, # repeats for morph.opening to separate islands
           'open2d': 0, # flag & axis direction for 2D-opening (1=original axis, 2=flip 0-1, 3 =flip 0-2
           'splitsize': 100, # min. size threshold for islands to include in separation
           'upsample': 1, # upsampling factor
           'elongmin': 1.0, # minimal axis ratio for eligibility
           'tracklabel': 1, # variable keeping track of assigned labels
           'maxiter': 100 # ,max.iteration limit for assigning boundary voxels. Should not be reachable. If aborted because of this limit, there will be voxels left unassigned!
           }
    if keywords:
        for xx in keywords: aKPar[xx]=keywords[xx]

    # 1. check if object is eligible (size & shape criteria)
    # 2. call split
    # 3. determine if split occurred (NEW labels)
    # 4. recurse on all NEW labels
    print((" entering SingleIslandSplitIterative_singleSplit, tracklabel ",aKPar['tracklabel']))

    # --- eligibility criterion: size
    aObjSize=np.count_nonzero(aImgData2)
    if aObjSize<aKPar['splitsize']:
        Plib_log.logMsg(aKPar['log'],"%i voxel object too small. returning" %(aObjSize ),'info')
        print(("label returning is ", np.unique(aImgData2)))
        return aImgData2
    # --- eligibility criterion: shape
    # we do a simple ratio of the 2nd moment, which gives the spread in the 3 coordinate axes
    # this is suboptimal as it does not consider the orientation of the object, but only spread respective to ijk axes. But since our shape criterion will likely apply to smaller objects, this should not be too significant a limitation
    # aObjMoment2 is a 3x1 vector with the variance of data spread along each axis
    aObjMoment2= np.sqrt(scipy.stats.moment(np.argwhere(aImgData2>0),moment=2))
    # we only use the ratio of the largest 2, i.e. we ignore the 3rd "flat" dimension
    ai=np.argsort(aObjMoment2)
    aMRatio= aObjMoment2[ai[-1]]/aObjMoment2[ai[-2]]
    if aMRatio<aKPar['elongmin']:
        Plib_log.logMsg(aKPar['log'],"%.2f axis ratio too small. returning" %(aMRatio ),'info')
        return aImgData2

    aObjCount_pre=len(np.unique(aImgData2))-1
    aKPar['newLabelOffset'] =aKPar['tracklabel']
    aKPar['dynamic']=True
    aKPar['openreps']=1
    aData3=SingleIslandSplit(aImgData2,**aKPar)
    aObjCount_post=len(np.unique(aData3))-1
    #  --- if we have new labels, we recurse on those
    if aObjCount_post==aObjCount_pre:
        print ("no splitting ocurred. returning unchanged")
        return aImgData2
        # --- still here: recurse/on newly split objects:
    Plib_log.logMsg(aKPar['log'],"obj count rose from %i to %i" %(aObjCount_pre, aObjCount_post),'info')
    aKPar['tracklabel']+=aObjCount_post
    print(("recursion on newly split objects...updating tracklabel to ",aKPar['tracklabel']))
    #print "skipping"
    #return aData3

    aRes=SingleIslandSplitIterative(aData3,**aKPar)
    print ("returning from SingleIslandSplitIterative_singleSplit")
    return aRes

# =============================================================
def SingleIslandSplit(aImgData2,**keywords):
    """ applies a morphological opening + connectivity to relabel an image object into sub-objects
    # this works best if image contains only 1 object, for multiple objects, apply connectivity first and then call this for each object separately
    called by MPff_IslandSplit
    # this procedure applies morphological opening and then relabels the remaining map. The intermediate voxels (removed in the opening) are relabeled based on proximity to the new objects. This is done by iterative grey_dilation of the new labels until all missing voxels have a "closest" object assigned. To avoid small islands to disappear completely we restrict this procedure only to objects > aParDict['splitsize']
    # this scheme, as implemented, has a downside: currently, depending on opening strength, esp. iterations, large objects can acquire voxels of small objects. This is because the opening affects smaller/thinner objects more than the large ones. Their removed pixels will then be farther away from the remaining core than neighboring pixels of adjacent objects, which leads to those pixels now being assigned to the other object. Since we split each object separately, this effect is limited and will affect only newly split objects.
    update 2019-04-03: added iteration dynamic: if 'openreps'>1 and we find that the object is erased entirely, we retry with openreps-1. This will increase the number of small objects split successfully
    update 2019-04-24: add upsampling option: upsample the entire image to provide more voxels to work with. Then downsample/map back to original once re-labeling is obtained.
    """

    import scipy.ndimage
    import scipy.misc

    import MPlib_FileIO
    
    aKPar={'log': None,  # logger object
           'dim': 3 ,# connectivity dimensionality, default =3
           'connectivity': 2 ,# connecrtivity type 1=3D cross, 2=cube w/o corners, 3=full cube
           'newLabelOffset': 0, # start new labels here instead of 1
           'openkernel': 3, # kernel for opening to separate islands
           'openreps': 1, # repeats for morph.opening to separate islands
           'open2d': 0, # flag & axis direction for 2D-opening (1=original axis, 2=flip 0-1, 3 =flip 0-2
           'splitsize': 100, # min. size threshold for islands to include in separation
           'dynopen': False, # open until split occurs
           'upsample': 1, # upsampling factor
           'maxiter': 300 # ,max.iteration limit for assigning boundary voxels. Should not be reachable. If aborted because of this limit, there will be voxels left unassigned!
           }
    if keywords:
        for xx in keywords: aKPar[xx]=keywords[xx]

    # --- build morph. opening kernel:
    aFKernel=KernelBuild(aKPar['openkernel'],K2D=aKPar['open2d'])
    aConnectivityKernel=scipy.ndimage.generate_binary_structure(aKPar['dim'],aKPar['connectivity'] )

    #  -- upsample
    # note scipy.misc.imresize uses PIL and gives errors, suboptimal dependency
    if aKPar['upsample']>1:
        aImgData=scipy.ndimage.zoom(aImgData2,aKPar['upsample'],prefilter=False,order=0)
    else: aImgData=aImgData2

    # --- apply opening:
    aFullSize=np.count_nonzero(aImgData>0)
    
    aVol_LargeObjectsOpen=np.zeros(aImgData.shape, dtype=np.int16)

    aFullSizeOpen=0
    aContinueOpening=True
    if aKPar['dynopen']: aReps=1
    else: aReps=aKPar['openreps']
    aOpenBuf=np.zeros(aImgData.shape,dtype=np.uint16)
    while aContinueOpening:
        scipy.ndimage.binary_opening(aImgData>0,structure=aFKernel,
                                 iterations=aReps,
                                 output=aVol_LargeObjectsOpen)
        aFullSizeOpen=np.count_nonzero(aVol_LargeObjectsOpen)
        if aKPar['dynopen']:
            aNewObjectNum = scipy.ndimage.label( aVol_LargeObjectsOpen,aConnectivityKernel,output=aOpenBuf)
            #aNewObjectNum=aNewObjectNum[1]
            aContinueOpening=aFullSizeOpen>2 and aNewObjectNum<2
            
            if aContinueOpening and aReps<aKPar['openreps']:
                Plib_log.logMsg(aKPar['log'],"%i voxel object did not split with %i reps. Retrying with +1 reps" %(aFullSize,aReps ),'info')
            aReps+=1
            #aNII=MPlib_FileIO.makeNifti(aOpenBuf,None)
            #aTmName="/Data/Data_Synced/MPL_test/Filter/IslandSplit/synth/_DynOpen_L%02d_r%i.nii.gz" %(aKPar['newLabelOffset'],aReps)
            #MPlib_FileIO.writeNifti(aNII,aTmName)
        else:
            # we apply a static amount of reps and reduce if nothing is left:
            aContinueOpening=aFullSizeOpen<2 and aReps>1
            if aContinueOpening:
                aReps-=1
                Plib_log.logMsg(aKPar['log'],"%i voxel object too small for opening with %i-voxel kernel at %i reps" %(aFullSize,aKPar['openkernel'],aReps ),'info')
                Plib_log.logMsg(aKPar['log'],"retrying with  %i reps" %(aReps),'info')


    if aFullSizeOpen<2:
            Plib_log.logMsg(aKPar['log'],"%i voxel object too small for any opening. returning" %(aFullSize ),'info')
            return aImgData2


    #Plib_log.logMsg(aKPar['log'],"MPlib_Image.IslandSplit: large object mask after %i rounds of opening: %i voxels" %(aParDict['openreps'],aFullSize),'info')
    aVol_BoundaryObjects=np.logical_and(np.logical_not(aVol_LargeObjectsOpen),aImgData>0) # identify the boundary voxels (voxels removed in opening)
    aBoundaryVoxelAI=np.where(aVol_BoundaryObjects)
    #Plib_log.logMsg(aKPar['log'],"MPlib_Image.Islands separation: voxels removed in opening: %i " %(len(aBoundaryVoxelAI[0])),'info')
    # re-apply connectivity:
    aVol_LargeObjectsNewLabel=np.zeros(aImgData.shape, dtype=np.int16) # recycle from above. This holds the new but shrunk objects
    aNewObjectNum = scipy.ndimage.label( aVol_LargeObjectsOpen,aConnectivityKernel,output=aVol_LargeObjectsNewLabel)

    # optional label offset:
    if aKPar['newLabelOffset']>0: aVol_LargeObjectsNewLabel=(aVol_LargeObjectsNewLabel>0)*(aVol_LargeObjectsNewLabel+aKPar['newLabelOffset'])

    #Plib_log.logMsg(aKPar['log'],"MPlib_Image.Islands separation: large object split found %i NEW objects (%i voxels) " %(aNewObjectNum, np.count_nonzero(aVol_LargeObjectsNewLabel)),'info')
    
    # Note: scipy.ndimage.grey_dilation (as of empirical testing) will overwrite preassigned labels, i.e. boundaries will shift once objects collide. Since we iterate until all boundary voxels are assigned, such collisions do regularly occur, hence we mask the output with the previous iteration and keep only the newly added voxels

    # dilate the new labels until all boundary voxels are assigned:
    # note that, depending on object shape, this may still lead to voxels assigned to "disjointed" objects, i.e. boundary voxels of a very narrow object are eroded away and "grow back more slowly" in the dilation than those of a neighbor object, hence the other object reaches them first and they are assigned there. Only remedy would be a separate connectivity test at the end and run a second iteration, or do a full N-square point-to-point distance comparison to find the closest point in the sample. The latter may quickly become computationally prohibitive for large objects.
    aResdiualVoxelsUnassigned=1
    aLargeObjectsDilate=np.copy(aVol_LargeObjectsNewLabel) # recycle above buffer
    ii=0
    while aResdiualVoxelsUnassigned>0:
        aLblBuf3=np.zeros(aImgData.shape, dtype=np.int16) # recycle above buffer
        scipy.ndimage.grey_dilation(aLargeObjectsDilate,footprint=aFKernel,output=aLblBuf3,mode='constant', cval=0) # footprint=aFKernel

        aNewlyAddedBuf=aLblBuf3*np.logical_not(aLargeObjectsDilate)
        aLargeObjectsDilate+=aNewlyAddedBuf
        aUnassignedBuf=np.logical_and(np.logical_not(aLargeObjectsDilate),aVol_BoundaryObjects)
        aResdiualVoxelsUnassigned=np.count_nonzero(aUnassignedBuf)
        #Plib_log.logMsg(aKPar['log'],"MPlib_Image.Islands separation: boundary fill iteration %i. voxels left to assign: %i" %(ii,aResdiualVoxelsUnassigned),'info')
    
        ii+=1
        if ii>aKPar['maxiter']:
            Plib_log.logMsg(aKPar['log'],"%i iteration limit reached: %i voxels remain unassigned" %(ii,aResdiualVoxelsUnassigned),'warning')
            break

    # add the boundary labels to the original labelmap aVol_LargeObjectsOpen
    aVol_LargeObjectsNewLabel[aBoundaryVoxelAI]=aLargeObjectsDilate[aBoundaryVoxelAI]
    Plib_log.logMsg(aKPar['log'],"%i voxel object split into %i parts (%i iterations)" %(aFullSize,aNewObjectNum,ii),'info')

    #  -- downsample back to original resolution:
    if aKPar['upsample']>1:
        aRes=scipy.ndimage.zoom(aVol_LargeObjectsNewLabel,1.0/float(aKPar['upsample']),prefilter=False,order=0)
    else: aRes=aVol_LargeObjectsNewLabel

    return aRes

# =============================================================
def npinspect(fObject):
    """debug: object inspector"""
    
    import pprint
    if fObject==None: return "None"
    aBase=fObject.base
    if aBase==None: return "owns its own: %s" %(pprint.pformat(fObject.data))
    else:
        try: return "has base %s" %(pprint.pformat(fObject.base.data))
        except: return "exception. cannot determine object base"
