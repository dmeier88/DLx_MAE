#! /usr/bin/env python
# Plib_nifti.py: basic NIfTI functionality without numpy or nibabel
# dependencies:  requires python modules array,mimetypes, math

'''
    examples:
    import Plib_Nifti
    
    # ---- read header only of NIFTI image (.nii or .nii.gz):
    aHeader = Plib_Nifti.ReadNIIHeader('MSsample_T2_bri_SHORT.nii')
    aHeader['dim'][1:4]
    
    # ---- read entire NIFTI image header + data block (.nii or .nii.gz):
    aNII = Plib_Nifti.ReadNII('MSsample_T2_bri_SHORT.nii.gz')
    aNII[0]['dim'][1:4] # aNII[0] is the parsed header
    len(aNII[1]) , aNII[1].typecode
    
    # ---- read NIFTI image and extract dynamic range
    aNII = Plib_Nifti.ReadNII('MSsample_T2_bri_SHORT.nii.gz')
    aRange = Plib_Nifti.GetNIIWinLev(aNII[1],percentile=[0.1,0.9],skip=6, mask=0.8)
    
    # ---- read NIFTI image and manually set dynamic range
    aNII = Plib_Nifti.ReadNII('MSsample_T2_bri_SHORT.nii.gz')
    aNII[0]['cal_min'][0]=100
    aNII[0]['cal_max'][0]=800
    Plib_Nifti.WriteNII(aNII, 'MSsample_T2_bri_SHORT_edit.nii')

    # ----to setup an interactive stream logger only:
    [aLogHandlerID,aLog]=Plib_log.initLogger('MyLogger',level='info', handlers='stream',mainlevel='debug')
    Plib_log.logMsg(aLog,'Hi','info')

    # ---- set cal_min and cal_max fields in NIFTI to dynamic range
    Plib_Nifti.SetNIIWinLev('MSsample__T2_bri_SHORT.nii.gz',percentile=[0.1,0.9],skip=6, mask=0.8,verbose=True)
    import importlib
    importlib.reload(Plib_Nifti)

'''

import Plib_log
import Plib_fileIO
import Plib_image

import numpy as np
import os

# =============================================================
# =============================================================
def aNiftiHeaderFormat():
    # returns list of tuples that defines the nifti header format
    # (aNIIfmt,aDataTypeLUT,aStringFields) = aNiftiHeaderFormat()
    # aNIIfmt : list of tuples that defines the nifti header format
    #           each tuple : aNIIfmt[:]=(field name, number of bytes, datatype)
    #                        datatype as defined by array class
    # aDataTypeLUT: Lookup table from the NIfTI datatype code to python variable types
    #               and array type codes. e.g. aDataTypeLUT[str(4)] = ('int16','DT_INT16','h', 2,4)
    #               means NIfTI.datatype=4 is a 16-bit integer or array.array('h'), 2 Bytes
    # aStringFields: list of header fields to be interpreted as strings
    #
    
    # note that the NIfTI format has some but not all single byte datatype (char) elements
    # interpreted as strings. To distinguish those the function returns this list:
    aStringFields=['data_type', 'db_name', 'descrip','aux_file','intent_name']
    
    # tuple list defining the binary NIFTI header structure. Fields in order.
    # tuple = (tag name, number of elements, datatype code string, number of bytes per element)
    # datatype as defined by array class (c=8-bit character, i= int32, f=float, h=short, d=double
    aNIIfmt=[
        ('header_size',1,'i',4),
        ('data_type',10,'c',1),
        ('db_name',18,'c',1),
        ('extents',1,'i',4),
        ('session_error',1,'h',2),
        ('regular',1,'c',1),
        ('dim_info',1,'c',1),
        ('dim',8,'h',2),
        ('intent_p1',1,'f',4),
        ('intent_p2',1,'f',4),
        ('intent_p3',1,'f',4),
        ('intent_code',1,'h',2),
        ('datatype',1,'h',2),
        ('bitpix',1,'h',2),
        ('slice_start',1,'h',2),
        ('pixdim',8,'f',4),
        ('vox_offset',1,'f',4),
        ('scl_slope',1,'f',4),
        ('scl_inter',1,'f',4),
        ('slice_end',1,'h',2),
        ('slice_code',1,'c',1),
        ('xyzt_units',1,'c',1),
        ('cal_max',1,'f',4),
        ('cal_min',1,'f',4),
        ('slice_duration',1,'f',4),
        ('toffset',1,'f',4),
        ('glmax',1,'i',4),
        ('glmin',1,'i',4),
        ('descrip',80,'c',1),
        ('aux_file',24,'c',1),
        ('qform_code',1,'h',2),
        ('sform_code',1,'h',2),
        ('quatern_b',1,'f',4),
        ('quatern_c',1,'f',4),
        ('quatern_d',1,'f',4),
        ('quatern_x',1,'f',4),
        ('quatern_y',1,'f',4),
        ('quatern_z',1,'f',4),
        ('srow_x',4,'f',4),
        ('srow_y',4,'f',4),
        ('srow_z',4,'f',4),
        ('intent_name',16,'c',1),
        ('magic',4,'c',1)
      ]
    
    # meant for lookup from Nifti datatype. Key = Nifti datatype code
    # tuple = ( variable type, NIFTI enum, python array type code, number of bytes, Nifti datatype code again
    aDataTypeLUT={
            '2':    ('uint8','DT_UINT8' ,'B',1,2), #/! unsigned char. /
            '4':    ('int16','DT_INT16','h', 2,4),         #/! signed short. /
            '8':    ('int32','DT_INT32','i'     ,4,8),               #/! signed int. /
            '16':   ('float32','DT_FLOAT32','f'    ,4,16),         #/! 32 bit float. /
            '32':   ('complex64','DT_COMPLEX64',''      ,8,32), #/! 64 bit complex = 2 32 bit floats. /
            '64':   ('float64','DT_FLOAT64','d'    ,8,64),  #/! 64 bit float = double. /
            '128':  ('rgb24','DT_RGB24',''     ,3,128) ,        #/! 3 8 bit bytes. /
            '256':  ('int8','DT_INT8','b'      ,1,256) ,         #/! signed char. /
            '512':  ('uint16','DT_UINT16' ,'H'  ,2,512) ,    #/ unsigned short (16 bits)     /
            '768':  ('uint32','DT_UINT32' ,'I'       ,4,768) ,      #/ unsigned int (32 bits)   /
            '1024': ('int64','DT_INT64' ,'l'       ,8,1024) ,        #/ long long (64 bits)      /
            '1280': ('uint64','DT_UINT64'  ,'L'         ,8,1280) ,      #/ unsigned long long (64 bits) /
            '1536': ('float128','DT_FLOAT128',''         ,16,1536 ) ,#/ long double (128 bits)   /
            '1792': ('complex128','DT_COMPLEX128','',16,1792) ,    #/ double pair (128 bits)   /
            '2048': ('complex256','DT_COMPLEX256','',32,2048)     #/ long double pair (256 bits)  /
           }
    
    # redundant. not returned see Plib_image.NiftiDataType
    aDataTypeLUTReverse=[  ('uint8','DT_UINT8' ,1,2), #/! unsigned char. /
                ('int16','DT_INT16',     2,4),         #/! signed short. /
                ('int32','DT_INT32'     ,4,8),               #/! signed int. /
                ('float32','DT_FLOAT32'    ,4,16),         #/! 32 bit float. /
                ('complex64','DT_COMPLEX64'      ,8,32), #/! 64 bit complex = 2 32 bit floats. /
                ('float64','DT_FLOAT64'    ,8,64),  #/! 64 bit float = double. /
                ('rgb24','DT_RGB24'     ,3,128) ,        #/! 3 8 bit bytes. /
                ('int8','DT_INT8'      ,1,256) ,         #/! signed char. /
                ('uint16','DT_UINT16'   ,2,512) ,    #/ unsigned short (16 bits)     /
                ('uint32','DT_UINT32'        ,4,768) ,      #/ unsigned int (32 bits)   /
                ('int64','DT_INT64'        ,8,1024) ,        #/ long long (64 bits)      /
                ('uint64','DT_UINT64'           ,8,1280) ,      #/ unsigned long long (64 bits) /
                ('float128','DT_FLOAT128'         ,16,1536 ) ,#/ long double (128 bits)   /
                ('complex128','DT_COMPLEX128',16,1792) ,    #/ double pair (128 bits)   /
                ('complex256','DT_COMPLEX256',32,2048)     #/ long double pair (256 bits)  /
                ]

    return (aNIIfmt,aDataTypeLUT,aStringFields)



# =============================================================
# =============================================================
def ReadNIIHeader(fFileName,**keywords):
    # reads NIFTI header, parsed in a dictionary of arrays, with keys as defined in aNiftiHeaderFormat()
    # recognition of a .gz file via mimetype for now. Reading the magic number ("\x1f\x8b\x08") would be more reliable
    
    import array
    import mimetypes
    aNIIfmt=aNiftiHeaderFormat()
    #with gzip.open(aF,'rb') as aFid: bb=aFid.read()
    #with gzip.open(aF,'rb') as aFid: bb2=array.fromfile(aFid, 100)
    #aBuf=[struct.unpack('i',bb[xx:xx+4])[0] for xx in range(1392,4,92275040)]

    # ------- build default header dict
    aNIIHeader={}
    for xx in aNIIfmt[0]: aNIIHeader[xx[0]]=array.array(xx[2] )
    
    # ------- check if file is zipped
    aType=mimetypes.guess_type(fFileName)
    if aType[1] and 'gzip' in aType[1]:
        import gzip
        fMaxHeaderSize=352 # otherwise read() will read the data-block also
        # support for gzip: array.fromfile seems to have trouble recognizing the fid produced by gzip.open(aF,'rb'), so the straightforward solution to simply replace "open()" with "gzip.open" will not work for reading into arrays directly, we have to read into a buffer first and then parse the buffer via array.fromstring. The latter requires that we compute the number of bytes for each header field ourself, because there is no count input as in .fromfile
        try:
            aFid=gzip.open(fFileName,'rb')
            aBuf=aFid.read(fMaxHeaderSize)
            aFid.close()
        except: raise Exception ('Plib_Nifti: could not open zipped NII file for reading: %s' %(fFileName) )
        aCount=0
        for xx in aNIIfmt[0]:
            aNIIHeader[xx[0]].fromstring(aBuf[aCount:aCount+xx[1]*xx[3]])
            aCount+=xx[1]*xx[3]
    else:
        aFid=open(fFileName, "rb")
        for xx in aNIIfmt[0]:
            aNIIHeader[xx[0]].fromfile(aFid, xx[1])
        aFid.close()
    return aNIIHeader

# =============================================================
# =============================================================
def NiftiDataType(fNewTypeString,**keywords):
    """given a generic type string, returns matching NIFTI datatype and bitpix fields

    keywords:
        match=dtnum will match for the datatype code instead of string (e.g. when copying from another image)
    # returns tuple with [1]= bitpix, [2]=NIFTI datatype,
    LUT as tuples (names1, NIFTI DT_NAME, bitpix, NIFTI datatype code)
    # e.g.          aHdr = aImg.get_header()
    #               aRawHdr is a dictionary, so we can edit directly:
    #               aRawHdr = aHdr.structarr
    #               aNewType=NiftiDataType(fNewTypeString,matchtype=fMatchType, log=fLogger)
    #               aRawHdr['datatype']=aNewType[2]
    #               aRawHdr['bitpix']=8*aNewType[1] # table has bytes per voxel.
    """
    fMatchType='contain' # for matching typestring, vs. 'contain'
    fLogger=None

    if 'matchtype' in keywords: fMatchType=keywords['matchtype']
    if 'log' in keywords: fLogger=keywords['log']

    aTypeLUT=[('int8,char,DT_INT8,NIFTI_TYPE_INT8', 1, 256),  # /! signed char. /
              ('uint8,uchar,DT_UINT8,NIFTI_TYPE_UINT8', 1, 2),  # /! unsigned char. /
              ('uint8,boolean,DT_UINT8,NIFTI_TYPE_UINT8' ,1,2),  #/! boolean as unsigned char. /
              ('int16,short,DT_INT16,NIFTI_TYPE_INT16',     2,4),  #/! signed short. /
              ('int32,DT_INT32,NIFTI_TYPE_INT32'     ,4,8),  #/! signed int. /
              ('float,float32,DT_FLOAT32,NIFTI_TYPE_FLOAT32'    ,4,16),  #/! 32 bit float. /
              ('complex64,DT_COMPLEX64,NIFTI_TYPE_COMPLEX64'      ,8,32),  #/! 64 bit complex = 2 32 bit floats. /
              ('float64,double,DT_FLOAT64,NIFTI_TYPE_FLOAT64'    ,8,64),  #/! 64 bit float = double. /
              ('rgb,rgb24,DT_RGB24,NIFTI_TYPE_RGB24'     ,3,128) ,  #/! 3 8 bit bytes. /
              ('ushort,uint16,DT_UINT16,NIFTI_TYPE_UINT16'   ,2,512) ,  #/ unsigned short (16 bits)     /
              ('uint32,DT_UINT32,NIFTI_TYPE_UINT32'        ,4,768) ,  #/ unsigned int (32 bits)   /
              ('int64,DT_INT64,NIFTI_TYPE_INT64'        ,8,1024) ,  #/ long long (64 bits)      /
              ('uint64,DT_UINT64,NIFTI_TYPE_UINT64'           ,8,1280) ,  #/ unsigned long long (64 bits) /
              ('float128,longdouble,DT_FLOAT128,NIFTI_TYPE_FLOAT128'         ,16,1536 ) ,  #/ long double (128 bits)   /
              ('complex128,DT_COMPLEX128,NIFTI_TYPE_COMPLEX128',16,1792) ,  #/ double pair (128 bits)   /
              ('complex256,DT_COMPLEX256,NIFTI_TYPE_COMPLEX256',32,2048)  #/ long double pair (256 bits)  /
              ]
    # ---------- find new type string in LUT
    if 'dtnum' in fMatchType:
        aMatch=[ii for ii,xx in enumerate(aTypeLUT) if fNewTypeString== xx[2]]
    else:
        if 'contain' in fMatchType: aMatch=[ii for ii,xx in enumerate(aTypeLUT) if fNewTypeString in xx[0]]
        else: aMatch=[ii for ii,xx in enumerate(aTypeLUT) if fNewTypeString in xx[0].split(',')]

    if len(aMatch)<1:
        aMsg="No match found for type string %s." %(fNewTypeString)
        Plib_log.logMsg(fLogger,aMsg,'error')
        raise Exception(aMsg)
    if len(aMatch)>1:
        Plib_log.logMsg(fLogger,"multiple (%i) matches found for type string %s. Choosing first: %s" %(len(aMatch), fNewTypeString,aTypeLUT[aMatch[0]]),'debug')

    aNewType=aTypeLUT[aMatch[0]] # tuple with [1]= bitpix, [2]=NIFTI datatype

    return(aNewType)

def GetNiftiDataType(fNiftiImg,**keywords):
    """returns datatype of NIFTI object. If fNiftiImg is string, reads the associated file.
    """
    #  note that nibabel does not read the image data until a call to get_data, i.e. by default we read the header only, not entire image block.
    # return NIFTI image datatype string

    fLogger=None

    if keywords:
        if 'log' in keywords: fLogger=keywords['log']


    # ---------- load Nifti image (if given as filename)
    if isinstance(fNiftiImg,str):
        Plib_log.logMsg(fLogger,"reading %s:" %(fNiftiImg) ,'info')
        try: aImg = Plib_fileIO.readNifti(fNiftiImg)
        except:
            aMsg="cannot read NIFTI image %s:" %(fNiftiImg)
            Plib_log.logMsg(fLogger,aMsg,'error')
    else: aImg=fNiftiImg
    # ---------- NIFTI header
    aHdr = aImg.get_header()
    # aRawHdr is a dictionary, so we can edit directly:
    # aRawHdr = aHdr.structarr

    return aHdr['datatype']

# =============================================================
# =============================================================
def makeNifti(data=None,header=None,size=None,log=None,nii=None,nifti1pair=False,type=None,forceHeaderDataType=False):
    """create new NIFTI image based on numpy data and/or header
    data: numpy array with image data block, if not provided an empty array is created with dimensions from header
    header: nifti header (dict) with dimensions, orientation etc.
    size: alternative to provide only image dimensions. If specified, then data & settings in header will be ignored
    nifti1pair (False):  flag to create as old .img/.hdr Analyze format
    type: (None): explicit type cast,
    forceHeaderDataType: (False) by default if the numpy data type does not match the header datatype
                         then the datatype the numpy array is used. If set to True then the datatype of the
                         header is used
    """

    import nibabel as nib
    if nii is not None:
        aHeader = nii.header
        data = np.asanyarray(nii.dataobj)
    elif header is not None:
        if isinstance(header, nib.nifti1.Nifti1Header): aHeader = header.copy()
        elif isinstance(header, dict):
            import copy
            aHeader = copy.deepcopy(header)
    else:
        aHeader =nib.nifti1.Nifti1Header()

    if size is not None:
        aData = np.zeros(size)
        if aHeader is not None:
            aHeader['dim'][0] = len(size)
            for ii,xx in enumerate(size): aHeader['dim'][1+ii]=xx
    elif data is None:
        if header is None:
            Plib_log.logMsg(log,'cannot create NIFTI, need data, header or size as input' ,'warning')
            return None
        else:
            # ---- get dimensions from header
            aSize = header['dim'][1:8]
            # ---- support 4+D:
            for ii in [6,5,4]:
                if aSize[ii]<=1: aSize=aSize[:ii]
                else: break
        aData = np.zeros(aSize)
    else: aData = data

    # ----- type conversions:
    # a type conversion is made if either the current numpy datatype does not match the datatype of the header
    # or if an explicit new datatype is requested via "type". In the former case the numpy datatype is used
    # and the header entries are overwritten. For the reverse (i.e. cast the numpy to the header) use forceHeaderDataType
    if type is None and GetNiftiDataTypeAsString(aHeader) != str(aData.dtype) and not forceHeaderDataType:
        type = str(aData.dtype)
        Plib_log.logMsg(log,'datatype (%s) does not match sample header, using %s' %(aData.dtype,type),'info')

    if forceHeaderDataType: type = GetNiftiDataTypeAsString(aHeader)

    if type is not None:
        aNewType = NiftiDataType(type,log=log)
        aNewTypeString = aNewType[0].split(',')[0]
        Plib_log.logMsg(log,'setting NIFTI datatype as %s' %aNewTypeString,'info')
        aHeader['datatype'] = aNewType[2]
        aHeader['bitpix'] = 8*aNewType[1]
        aData = aData.astype(aNewTypeString)

    if nifti1pair: aRes = nib.Nifti1Pair(aData, None, header=aHeader)
    else: aRes = nib.Nifti1Image(aData, None, header=aHeader)

    # --- apply slope & intercept
    # scale & intercept are IGNORED by the nib.Nifti1Image() constructor and set to nan
    # which would prompt the nibabel save to apply a new scaling. To prevent this and
    # slope & intercept must be set explicitly to 1,0 , respectively
    if header is not None and not np.isnan( header['scl_slope']):
        Plib_log.logMsg(log, 'applying explicit slope/header as %f,%f' %(header['scl_slope'],header['scl_inter']), 'info')
        aRes.header.set_slope_inter(header['scl_slope'],header['scl_inter'])

    return aRes


# =============================================================
# =============================================================
def NiftiTypeCast(fNiftiImg,fNewTypeString,**keywords):
    """ type casting on NIFTI image. fNiftiImg = filename or nibabel struct, fNewTypeString= string with new type
        keywords:
            log: logger object
            matchtype: 'match' vs. 'contain'
            save: filename to save result NIFTI
            clip: clip negative values (avoid aliasing when casting to uint)
            resetslope: reset NIFTI header fields slope & offset

    """

    # ---------- defaults & keys
    aKPar = {'log': None,  # logger object
             'matchtype': 'match',  # for matching typestring, vs. 'contain'
             'save': '',  # save to nifti
             'clip': False,  # clip negative values when saving as unsigned
             'min': 0,  # min. value for clipping/shifting
             'shift': False , # shift entire range to min=0 if negative values
             'resetslope': False  # save histogram PNG
    }

    if keywords:
        for xx in keywords: aKPar[xx] = keywords[xx]

    # ---------- load Nifti image (if given as filename)
    if isinstance(fNiftiImg,str):
        Plib_log.logMsg(aKPar['log'],"processing %s:" %(fNiftiImg) ,'info')
        try: aImg = Plib_fileIO.readNifti(fNiftiImg)
        except:
            aMsg="cannot load image %s:" %(fNiftiImg)
            Plib_log.logMsg(aKPar['log'],aMsg,'error')
            raise Exception(aMsg)
    else: aImg = fNiftiImg

    # ---------- NIFTI header & data
    aHdr = aImg.header
    aImgData = GetNiftiDataAsNumpy(aImg)
    # ---------- shift negative values
    aMinVal = aImgData.min()
    Plib_image.ShiftNegativeVal(aImgData, clip=aKPar['clip'], shift=aKPar['shift'], min=aKPar['min'], log=aKPar['log'])

    if aKPar['shift'] and aMinVal<0:
        Plib_log.logMsg(aKPar['log'],"shifting intensity range to bring %.1f to 0." %(aMinVal) ,'info')
        aImgData -= aMinVal

    # ---------- clip negative values
    if aKPar['clip']:
        aImgData[np.isnan(aImgData)] = 0 # remove NaN, otherwise np.sum throws an error
        aClipCount = np.sum(aImgData < 0)
        if aClipCount > 0:
            Plib_log.logMsg(aKPar['log'],"clipping %i voxels with negative values (min=%.2f,mean=%.2f) to 0." %(aClipCount,np.min(aImgData[aImgData<0]),np.mean(aImgData[aImgData<0])) ,'info')
            aImgData[aImgData < 0] = 0

    # ---------- update header for new datatype
    SetHeaderDatatype(aHdr, fNewTypeString, log=aKPar['log'], resetSlope=False)
    aImgData = CastNumpyToDataType(aImgData,fNewTypeString)

    # ----------- verify dynamic range
    aMin = np.min(aImgData)
    aMax = np.max(aImgData)
    aMean = np.mean(aImgData)
    aStd = np.std(aImgData)
    Plib_log.logMsg(aKPar['log'], "final intensity range %.2f-%.2f , mean = %.2f +- %.2f " %(aMin,aMax,aMean,aStd),'info')

    # ----------- create new NIB object
    aRes = makeNifti(data=aImgData,header=aHdr,type=fNewTypeString)

    # ----------- write NIFTI back out
    if aKPar['save']:
        Plib_log.logMsg(aKPar['log'], "saving as %s" %(aKPar['save']),'info')
        Plib_fileIO.writeNifti(aRes,aKPar['save'])
    # -----------return NIFTI object
    return aRes

# =============================================================
# =============================================================
def NiftiOrientationString(fNII,log=None):
    """determines orientation string from image ijk2ras orientation. Uses nibabel lib
    returns orientation string as 'LPS', 'PIL' etc. and main orientation as 'axi','sag','cor'
    e.g. aOrStr, aMainOr = NiftiOrientationString(Nibabel object)
    """
    import nibabel as nib

    try: aOrStr = nib.aff2axcodes(fNII.affine)
    except Exception as aErr:
        Plib_log.logMsg(log, "nibabel aff2axcodes failed for Nifti: %s" %aErr, 'warning')
        return '',''
    else:
        aResOr = ''.join(aOrStr)
        if aOrStr[2] in ['R','L']: aMainOr='sag'
        elif aOrStr[2] in ['S', 'I']: aMainOr = 'axi'
        elif aOrStr[2] in ['P', 'A']: aMainOr = 'cor'
        else:
            Plib_log.logMsg(log, "cannot determine main orientation from or.string %s" % aResOr, 'warning')
            aMainOr=''
    return aResOr, aMainOr

def NiftiOrientationMap(fOrientationString):
    """returns slice orientation indices (+1) for axi,sag, cor slices for a NIfti with orientation=fOrientationString
    fOrientationString=NiftiOrientationString(img). Note indices are +1, i.e. 1st index = 1 not 0
    If the order of dimension indices is not increasing, then the slice image has to be transposed:
    e.g. fOrientationString='RSA' (coronal) this yields  [[-1.  3.], [-3.  2.], [-1.  2.]], indicating:
    axial slice is [-1.  3.] --> [:,yy,:] and the x-axis has to be inverted
    sagittal slice is [-3.  2.] --> [xx,:,:].T and x-axis  has to be inverted
    coronal slice is [-1.  2.] -->  [:,:,xx]  and x-axis  has to be inverted
    e.g. fOrientationString='PIR' (sagittal):
    axial (LA): L -> -3 , A -> -1 -> dimension indices = [-3,-1] -> data [:,yy,:].T : transposed, x & y inverted
    sagittal (PS): P -> 1 , S -> -2 -> dimension indices = [1,-2] -> data [:,:,zz] : y inverted
    coronal (LS): L -> -3 , S -> -2 -> dimension indices = [-3,-2] > data [xx,:,:].T: transposed, x & y inverted
    returns 2 dicts aResIndices,aResTransposeFlag
    aResIndices = { 'axi':  [-3,-1] , 'sag': [1,-2], 'cor': [-3,-2] } ,
    aResTransposeFlag = { 'axi':  True , 'sag':False, 'cor': True}
    """
    aDimensionMap = np.zeros((3, 2))
    aPlotViewLUT = [('LA', 'RP'), ('PS', 'AI'), ('LS', 'RI')]
    for ii, view in enumerate(aPlotViewLUT):
        for xy in [0, 1]:
            try: aDimensionMap[ii, xy] = 1 + fOrientationString.index(view[0][xy])
            except:  aDimensionMap[ii, xy] = -1 - fOrientationString.index(view[1][xy])  # minus-sign denotes inverted axis

    aTransposeFlag = [None] * 3
    for ii, view in enumerate(aPlotViewLUT):
        aDimIndices = np.abs(aDimensionMap[ii, :]).astype(np.int16) - 1
        aDimSorted = np.sort(aDimIndices)
        # if the indices are not in ascending order the slice image/plot must be transposed
        aTransposeFlag[ii] = all(aDimIndices == aDimSorted)
    # -- repackage as dict:
    aResIndices = {xx:aDimensionMap[ii] for ii,xx in enumerate(['axi','sag','cor'])}
    aResTransposeFlag =  {xx:aTransposeFlag[ii] for ii,xx in enumerate(['axi','sag','cor'])}
    return aResIndices,aResTransposeFlag

# =============================================================
# =============================================================
def NiftiQuat2Mat(fNIIheader):
    """Return rotation/orientation matrix of NIFTI from quaternions
    taken directly from
    https://nifti.nimh.nih.gov/nifti-1/documentation/nifti1fields/nifti1fields_pages/quatern.html
    Note this will yield column vectors that form a right-hand system, whereas NIFTIGetOrientationMatrix()
    will yield a left-handed system with the z-axis direction reversed.
    """
    b = fNIIheader['quatern_b']
    c = fNIIheader['quatern_c']
    d = fNIIheader['quatern_d']
    a = np.sqrt(1.0-(b*b+c*c+d*d))
    Rx = [ a*a+b*b-c*c-d*d , 2*b*c-2*a*d ,    2*b*d+2*a*c ]
    Ry = [ 2*b*c+2*a*d ,    a*a+c*c-b*b-d*d , 2*c*d-2*a*b ]
    Rz = [ 2*b*d-2*a*c ,   2*c*d+2*a*b ,   a*a+d*d-c*c-b*b ] # *-1 for RAS
    return np.array([Rx,Ry,Rz])

def GetNiftiDataAsNumpy(fNibabelObject):
    """returns pointer to nifti image data as numpy array
    replaces deprecated .get_data() method
    Note: float32 is returned as float64

    """
    return np.asanyarray(fNibabelObject.dataobj)

# =============================================================
# =============================================================
def GetNiftiDataTypeAsString(fNiftiHeader):
    """returns datatype of NIFTI as string """
    aBuf = NiftiDataType(fNiftiHeader['datatype'],matchtype='dtnum')
    aTypeString = aBuf[0].split(',')[0]
    return aTypeString
