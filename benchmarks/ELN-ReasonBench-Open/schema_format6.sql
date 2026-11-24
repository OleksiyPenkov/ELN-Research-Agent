PRAGMA foreign_keys = ON;

CREATE TABLE DBSettings (
    SettingKey TEXT NOT NULL PRIMARY KEY,
    SettingValue TEXT
);

CREATE TABLE Users (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Username TEXT NOT NULL,
    Password TEXT NOT NULL,
    FirstName TEXT,
    LastName TEXT,
    Email TEXT,
    Role INTEGER NOT NULL,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    IsArchived TEXT NOT NULL,
    SortOrder INTEGER NOT NULL,
    TreeExpanded TEXT
);

CREATE TABLE UserDevices (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    UserId INTEGER NOT NULL,
    DeviceLabel TEXT NOT NULL,
    RefreshTokenHash TEXT NOT NULL,
    WebauthnCredentialId TEXT,
    WebauthnPublicKey BLOB,
    CreatedUtc TEXT NOT NULL,
    LastUsedUtc TEXT NOT NULL,
    RevokedUtc TEXT,
    DeviceKind TEXT,
    ProjectScope TEXT,
    FOREIGN KEY (UserId) REFERENCES Users(Id)
);

CREATE TABLE UsersHistory (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    IserId INTEGER NOT NULL,
    LastProject INTEGER NOT NULL,
    LastFolder INTEGER NOT NULL,
    LastItem INTEGER NOT NULL,
    LastItemChildren INTEGER NOT NULL
);

CREATE TABLE UserTreeState (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    UserId INTEGER NOT NULL,
    NodeKind INTEGER NOT NULL,
    NodeId INTEGER NOT NULL,
    Expanded TEXT NOT NULL,
    UNIQUE (UserId, NodeKind, NodeId)
);

CREATE TABLE ProjectGroups (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    OwnerId INTEGER NOT NULL,
    Title TEXT NOT NULL,
    SortOrder INTEGER,
    Expanded TEXT,
    Version INTEGER NOT NULL
);

CREATE TABLE Projects (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Title TEXT NOT NULL,
    FileFolder TEXT,
    Description TEXT,
    StartDate TEXT,
    EndDate TEXT,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    Expanded TEXT NOT NULL,
    IsArchived TEXT NOT NULL,
    SortOrder INTEGER NOT NULL,
    GroupID INTEGER,
    Version INTEGER NOT NULL,
    OwnerId INTEGER NOT NULL,
    FOREIGN KEY (OwnerId) REFERENCES Users(Id)
);

CREATE TABLE Folders (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ProjectID INTEGER NOT NULL,
    ParentFolderID INTEGER NOT NULL,
    Title TEXT NOT NULL,
    Description TEXT,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    Expanded TEXT NOT NULL,
    SortOrder INTEGER NOT NULL,
    Version INTEGER NOT NULL,
    FOREIGN KEY (ProjectID) REFERENCES Projects(Id)
);

CREATE TABLE ProjectPermissions (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ProjectID INTEGER NOT NULL,
    UserID INTEGER NOT NULL,
    AccessLevel INTEGER NOT NULL,
    GrantedBy INTEGER NOT NULL,
    GrantedDate TEXT NOT NULL,
    CanApproveProposals TEXT,
    CanAcceptConclusions TEXT,
    FOREIGN KEY (ProjectID) REFERENCES Projects(Id),
    FOREIGN KEY (UserID) REFERENCES Users(Id)
);

CREATE TABLE UserRoles (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Role INTEGER NOT NULL,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    ProjectId INTEGER NOT NULL,
    UserID INTEGER NOT NULL,
    FOREIGN KEY (ProjectId) REFERENCES Projects(Id),
    FOREIGN KEY (UserID) REFERENCES Users(Id)
);

CREATE TABLE EquipmentTypes (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Type TEXT NOT NULL,
    Description TEXT,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER
);

CREATE TABLE Equipments (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Model TEXT NOT NULL,
    Manufacturer TEXT NOT NULL,
    Location TEXT NOT NULL,
    BookingURL TEXT,
    InfoURL TEXT,
    Description TEXT,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    EquipmentTypeId INTEGER NOT NULL,
    FOREIGN KEY (EquipmentTypeId) REFERENCES EquipmentTypes(Id)
);

CREATE TABLE ActionTypes (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Kind INTEGER NOT NULL,
    ItemType INTEGER NOT NULL,
    Title TEXT NOT NULL,
    Description TEXT,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    EquipmentTypeId INTEGER,
    EquipmentId INTEGER,
    FOREIGN KEY (EquipmentTypeId) REFERENCES EquipmentTypes(Id),
    FOREIGN KEY (EquipmentId) REFERENCES Equipments(Id)
);

CREATE TABLE FileTypes (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Ext TEXT NOT NULL,
    Description TEXT,
    Icon BLOB,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER
);

CREATE TABLE FileTypeLinks (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ActionTypeID INTEGER,
    TypeID INTEGER,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    FOREIGN KEY (ActionTypeID) REFERENCES ActionTypes(Id),
    FOREIGN KEY (TypeID) REFERENCES FileTypes(Id)
);

CREATE TABLE ValueTypes (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Symbol TEXT NOT NULL,
    Title TEXT NOT NULL,
    Units TEXT NOT NULL,
    Description TEXT,
    CatID INTEGER,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    RangeMin REAL,
    RangeMax REAL
);

CREATE TABLE ReaderValueMappings (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ReaderId TEXT NOT NULL,
    KeyPattern TEXT NOT NULL,
    ReaderUnits TEXT NOT NULL,
    ValueTypeId INTEGER NOT NULL,
    Factor REAL NOT NULL,
    Label TEXT,
    FOREIGN KEY (ValueTypeId) REFERENCES ValueTypes(Id)
);

CREATE TABLE Items (
    ID INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ProjectID INTEGER NOT NULL,
    FolderID INTEGER NOT NULL,
    Level INTEGER NOT NULL,
    Type INTEGER NOT NULL,
    Title TEXT NOT NULL,
    Description TEXT,
    Properties TEXT,
    ParentID INTEGER NOT NULL,
    ActionType INTEGER,
    EquipmentId INTEGER,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    Expanded TEXT NOT NULL,
    SortOrder INTEGER,
    IsDeleted TEXT NOT NULL,
    DeletedDate TEXT,
    DeletedBy INTEGER,
    Version INTEGER NOT NULL,
    FOREIGN KEY (ActionType) REFERENCES ActionTypes(Id),
    FOREIGN KEY (EquipmentId) REFERENCES Equipments(Id)
);

CREATE TABLE Files (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Description TEXT,
    Title TEXT NOT NULL,
    Hash TEXT NOT NULL,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    TypeID INTEGER NOT NULL,
    ItemID INTEGER NOT NULL,
    Version INTEGER NOT NULL,
    FOREIGN KEY (TypeID) REFERENCES FileTypes(Id),
    FOREIGN KEY (ItemID) REFERENCES Items(ID)
);

CREATE TABLE DataValues (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ItemID INTEGER NOT NULL,
    TypeID INTEGER NOT NULL,
    RecType INTEGER NOT NULL,
    Value REAL NOT NULL,
    Tolerance REAL,
    Description TEXT,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    Version INTEGER NOT NULL,
    SourceKind INTEGER,
    SourceFileId INTEGER,
    ReaderId TEXT,
    ReaderVersion TEXT,
    KeyName TEXT,
    SourceNote TEXT,
    ReaderUnits TEXT,
    ConversionFactor REAL,
    FormulaId TEXT,
    FormulaVersion INTEGER,
    FOREIGN KEY (ItemID) REFERENCES Items(ID),
    FOREIGN KEY (TypeID) REFERENCES ValueTypes(Id)
);

CREATE TABLE DerivedValueInputs (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ResultValueId INTEGER NOT NULL,
    Role TEXT NOT NULL,
    InputValueId INTEGER NOT NULL,
    InputValue REAL NOT NULL,
    FOREIGN KEY (ResultValueId) REFERENCES DataValues(Id)
);

CREATE TABLE LabEntries (
    ID INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    EntryType TEXT NOT NULL,
    ItemID INTEGER,
    Title TEXT,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    Version INTEGER NOT NULL,
    TemplateId INTEGER,
    FormData TEXT,
    ProtocolType INTEGER,
    ValidationStatus INTEGER,
    EquipModel TEXT,
    EquipManufacturer TEXT,
    EquipLocation TEXT,
    FOREIGN KEY (ItemID) REFERENCES Items(ID)
);

CREATE TABLE ProtocolStatusHistory (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ProtocolId INTEGER NOT NULL,
    OldStatus INTEGER NOT NULL,
    NewStatus INTEGER NOT NULL,
    ChangedBy INTEGER NOT NULL,
    ChangedDate TEXT NOT NULL,
    Comment TEXT
);

CREATE TABLE LinkTypes (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ForwardText TEXT NOT NULL,
    ReverseText TEXT NOT NULL,
    Description TEXT,
    SortOrder INTEGER NOT NULL,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    CreatedBy INTEGER,
    ModifiedBy INTEGER
);

CREATE TABLE ItemLinks (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    SourceItemId INTEGER NOT NULL,
    TargetItemId INTEGER NOT NULL,
    LinkTypeId INTEGER,
    Label TEXT NOT NULL,
    Notes TEXT,
    CreatedBy INTEGER NOT NULL,
    CreatedDate TEXT NOT NULL,
    FOREIGN KEY (LinkTypeId) REFERENCES LinkTypes(Id)
);

CREATE TABLE Tags (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Name TEXT NOT NULL,
    Color TEXT,
    CreatedBy INTEGER NOT NULL,
    CreatedDate TEXT NOT NULL
);

CREATE TABLE ItemTags (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ItemId INTEGER NOT NULL,
    TagId INTEGER NOT NULL,
    CreatedDate TEXT NOT NULL
);

CREATE TABLE Comments (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ItemId INTEGER NOT NULL,
    UserId INTEGER NOT NULL,
    UserName TEXT NOT NULL,
    Text TEXT NOT NULL,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    Version INTEGER NOT NULL
);

CREATE TABLE Signatures (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ItemId INTEGER NOT NULL,
    UserId INTEGER NOT NULL,
    UserName TEXT NOT NULL,
    SignedDate TEXT NOT NULL,
    Meaning TEXT NOT NULL,
    Comment TEXT,
    ContentHash TEXT NOT NULL
);

CREATE TABLE Favorites (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    UserId INTEGER NOT NULL,
    ProjectId INTEGER NOT NULL,
    FolderId INTEGER,
    ItemId INTEGER,
    FavoriteType INTEGER NOT NULL,
    Title TEXT NOT NULL,
    CreatedDate TEXT NOT NULL
);

CREATE TABLE ViewerStates (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    UserId INTEGER NOT NULL,
    FileId INTEGER NOT NULL,
    PluginName TEXT NOT NULL,
    StateData TEXT NOT NULL,
    UpdatedDate TEXT NOT NULL
);

CREATE TABLE Templates (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Name TEXT NOT NULL,
    Description TEXT,
    Category TEXT,
    FormSchema TEXT,
    IsActive TEXT NOT NULL,
    Version INTEGER NOT NULL,
    ParentId INTEGER,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT
);

CREATE TABLE TemplateEquipmentTypes (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    TemplateId INTEGER NOT NULL,
    EquipmentTypeId INTEGER NOT NULL,
    UNIQUE (TemplateId, EquipmentTypeId),
    FOREIGN KEY (TemplateId) REFERENCES Templates(Id),
    FOREIGN KEY (EquipmentTypeId) REFERENCES EquipmentTypes(Id)
);

CREATE TABLE TemplateEquipments (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    TemplateId INTEGER NOT NULL,
    EquipmentId INTEGER NOT NULL,
    UNIQUE (TemplateId, EquipmentId),
    FOREIGN KEY (TemplateId) REFERENCES Templates(Id),
    FOREIGN KEY (EquipmentId) REFERENCES Equipments(Id)
);

CREATE TABLE ExperimentTemplates (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Name TEXT NOT NULL,
    Description TEXT,
    Category TEXT,
    StructureJSON TEXT NOT NULL,
    CreatedBy INTEGER NOT NULL,
    CreatedDate TEXT NOT NULL,
    ModifiedDate TEXT,
    Version INTEGER NOT NULL
);

CREATE TABLE AuditLog (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    EntityType INTEGER NOT NULL,
    EntityId INTEGER NOT NULL,
    Operation INTEGER NOT NULL,
    UserId INTEGER NOT NULL,
    Timestamp TEXT NOT NULL,
    Description TEXT
);

CREATE TABLE AuditRules (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    Title TEXT NOT NULL,
    ActionTypeID INTEGER NOT NULL,
    EquipmentID INTEGER NOT NULL,
    Severity INTEGER NOT NULL,
    IsActive TEXT NOT NULL,
    Description TEXT,
    Version INTEGER NOT NULL,
    CreatedBy INTEGER,
    ModifiedBy INTEGER,
    CreatedDate TEXT,
    ModifiedDate TEXT,
    FOREIGN KEY (ActionTypeID) REFERENCES ActionTypes(Id),
    FOREIGN KEY (EquipmentID) REFERENCES Equipments(Id)
);

CREATE TABLE AuditRuleFiles (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    AuditRuleID INTEGER NOT NULL,
    FileTypeID INTEGER NOT NULL,
    FOREIGN KEY (AuditRuleID) REFERENCES AuditRules(Id),
    FOREIGN KEY (FileTypeID) REFERENCES FileTypes(Id)
);

CREATE TABLE AuditRuleValues (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    AuditRuleID INTEGER NOT NULL,
    ValueTypeID INTEGER NOT NULL,
    FOREIGN KEY (AuditRuleID) REFERENCES AuditRules(Id),
    FOREIGN KEY (ValueTypeID) REFERENCES ValueTypes(Id)
);

CREATE TABLE Hypotheses (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ProjectId INTEGER NOT NULL,
    ParentId INTEGER,
    Title TEXT NOT NULL,
    Statement TEXT,
    ChangeText TEXT,
    Status INTEGER NOT NULL,
    Outcome INTEGER,
    Conclusion TEXT,
    KeyValueTypeId INTEGER,
    CreatedBy INTEGER NOT NULL,
    CreatedDeviceId INTEGER,
    CreatedDate TEXT NOT NULL,
    ContentHash TEXT,
    ModifiedDate TEXT,
    Version INTEGER NOT NULL
);

CREATE INDEX IX_Hypotheses_ProjectId ON Hypotheses (ProjectId);

CREATE TABLE HypothesisRuns (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    HypothesisId INTEGER NOT NULL,
    ItemId INTEGER NOT NULL,
    RunRole INTEGER NOT NULL,
    AddedBy INTEGER NOT NULL,
    AddedDate TEXT NOT NULL,
    UNIQUE (HypothesisId, ItemId)
);

CREATE INDEX IX_HypothesisRuns_ItemId ON HypothesisRuns (ItemId);

CREATE TABLE HypothesisEvidence (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    HypothesisId INTEGER NOT NULL,
    ItemId INTEGER NOT NULL,
    FileId INTEGER,
    ValueId INTEGER,
    Note TEXT,
    FileHash TEXT,
    ValueSnapshot REAL,
    AddedBy INTEGER NOT NULL,
    AddedDate TEXT NOT NULL
);

CREATE INDEX IX_HypothesisEvidence_ItemId ON HypothesisEvidence (ItemId);

CREATE TABLE HypothesisStatusHistory (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    HypothesisId INTEGER NOT NULL,
    OldStatus INTEGER NOT NULL,
    NewStatus INTEGER NOT NULL,
    ChangedBy INTEGER NOT NULL,
    ChangedDeviceId INTEGER,
    ChangedDate TEXT NOT NULL,
    Comment TEXT
);

CREATE TABLE Series (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    ProjectId INTEGER NOT NULL,
    Title TEXT NOT NULL,
    Purpose TEXT,
    Status INTEGER NOT NULL,
    TargetFolderId INTEGER,
    CreatedBy INTEGER NOT NULL,
    CreatedDate TEXT NOT NULL,
    CreatedVia INTEGER NOT NULL,
    ModifiedDate TEXT,
    Version INTEGER NOT NULL
);

CREATE INDEX IX_Series_ProjectId ON Series (ProjectId);

CREATE TABLE SeriesColumns (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    SeriesId INTEGER NOT NULL,
    RecType INTEGER NOT NULL,
    ValueTypeId INTEGER NOT NULL,
    SourceKey TEXT NOT NULL,
    ColumnRole INTEGER NOT NULL,
    SortOrder INTEGER NOT NULL,
    EntryLabel TEXT,
    UNIQUE (SeriesId, RecType, ValueTypeId, SourceKey)
);

CREATE TABLE SeriesFactors (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    SeriesId INTEGER NOT NULL,
    ValueTypeId INTEGER NOT NULL,
    RangeMin REAL,
    RangeMax REAL,
    ApprovedMin REAL,
    ApprovedMax REAL,
    SortOrder INTEGER NOT NULL,
    EntryLabel TEXT,
    UNIQUE (SeriesId, ValueTypeId)
);

CREATE TABLE SeriesFixedConditions (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    SeriesId INTEGER NOT NULL,
    ValueTypeId INTEGER NOT NULL,
    FixedValue REAL,
    Tol REAL,
    EntryLabel TEXT,
    UNIQUE (SeriesId, ValueTypeId)
);

CREATE TABLE SeriesSlots (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    SeriesId INTEGER NOT NULL,
    Origin INTEGER NOT NULL,
    AddedBy INTEGER,
    AddedDate TEXT,
    Reason TEXT
);

CREATE INDEX IX_SeriesSlots_SeriesId ON SeriesSlots (SeriesId);

CREATE TABLE SeriesSlotLevels (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    SlotId INTEGER NOT NULL,
    FactorId INTEGER NOT NULL,
    LevelValue REAL,
    UNIQUE (SlotId, FactorId)
);

CREATE INDEX IX_SeriesSlotLevels_SlotId ON SeriesSlotLevels (SlotId);

CREATE TABLE SeriesMembers (
    Id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    SeriesId INTEGER NOT NULL,
    ItemId INTEGER NOT NULL,
    SlotId INTEGER,
    AttemptState INTEGER NOT NULL,
    FailReason TEXT,
    AddedBy INTEGER,
    AddedDate TEXT,
    UNIQUE (SeriesId, ItemId)
);

CREATE INDEX IX_SeriesMembers_ItemId ON SeriesMembers (ItemId);
